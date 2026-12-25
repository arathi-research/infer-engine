"""CPU-only checks of the instrumented worker's private input and publication path."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import deep256_replay_fixture as replay


HERE = Path(__file__).resolve().parent
DRIVER = r'''
#include "deep256_worker_io.hpp"
#include <csignal>
#include <fcntl.h>
#include <iostream>
#include <sys/resource.h>
#include <unistd.h>

int main(int argc, char** argv) try {
    using namespace replay31;
    const auto& request = input();
    if (argc == 1) {
        std::cout << request.arm << (!segmented() ? " cold " : captures() ? " capture " : " cut ")
                  << request.ids.size() << '\n';
        return 0;
    }
    const char* name = argv[1];
    std::string_view op = argc == 3 ? argv[2] : "write";
    if (op == "limit") {
        rlimit limit{10, 10};
        std::signal(SIGXFSZ, SIG_IGN);
        if (setrlimit(RLIMIT_FSIZE, &limit)) return 2;
    }
    if (op == "write" || op == "limit") {
        write_private(name, sha256("a\0b", 3));
    } else {
        int fd = open_private(name);
        if (write(fd, "abc", 3) != 3 || access(name, F_OK) == 0) return 2;
        if (op == "abort") {
            abort_private(fd, name);
            return 0;
        }
        if (op == "race") {
            int other = open(name, O_CREAT | O_EXCL | O_WRONLY, 0600);
            if (other < 0 || write(other, "first", 5) != 5 || close(other)) return 2;
        }
        if (write(fd, "def", 3) != 3) return 2;
        finish_private(fd, name);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
'''


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


class WorkerIOTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve()
        cls.exe = cls.root / 'worker-io'
        cls.env = dict(PATH='/usr/bin:/bin', TMPDIR=str(cls.root), CUDA_VISIBLE_DEVICES='')
        subprocess.run(['g++', '-std=c++20', '-Wall', '-Wextra', '-Werror', '-I', HERE,
                        HERE / 'deep256_worker_io.cpp', '-x', 'c++', '-', '-l:libcrypto.so.3', '-o', cls.exe],
                       cwd=cls.root, env=cls.env, input=DRIVER, text=True, check=True)
        shared = tuple(range(replay.SPLIT))
        cls.ids = shared + (replay.VOCAB - 1,) * replay.SUFFIX
        branches = {'branch-a': [sha('test/a'), replay.TOTAL], 'branch-b': [sha('test/b'), replay.TOTAL]}
        bound = replay._bind(branches, ('test/a', shared + (1,) * replay.SUFFIX),
                             ('test/b', cls.ids), ('test/', shared))
        cls.header = ('replay31-v1', 'R', sha('worker'), bound.fixture_sha256, sha('build'), sha('recipe'),
                      bound.render_sha256, bound.ids_sha256)
        cls.tokens = ' '.join(map(str, cls.ids)) + '\n'
        cls.raw = ' '.join(cls.header) + '\n' + cls.tokens

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=self.root)
        self.addCleanup(tmp.cleanup)
        self.parent = Path(tmp.name)
        self.arm = self.parent / 'arm'
        self.arm.mkdir(mode=0o700)
        self.source = self.arm / 'input.txt'
        self.source.write_text(self.raw)
        self.source.chmod(0o600)

    def invoke(self, *args, path=None, reject=False):
        env = self.env.copy()
        if path != '':
            env['STRATA_REPLAY31_DIR'] = str(self.arm if path is None else path)
        result = subprocess.run([self.exe, *args], env=env, cwd=self.arm, capture_output=True,
                                text=True, timeout=5)
        self.assertEqual(result.returncode, int(reject), result.stderr)
        if reject:
            self.assertEqual(result.stdout, '')
            for private in (*self.header[2:], str(self.arm), '248319'):
                self.assertNotIn(private, result.stderr)
        return result.stdout

    def test_exact_arm_and_split(self):
        for arm in ('C1', 'T1', 'S1', 'R', 'S2', 'T2', 'C2', 'D1', 'W1', 'B1', 'B2', 'W2', 'D2',
                    'P1', 'P2', 'P3', 'P4'):
            self.source.write_text(self.raw.replace(' R ', f' {arm} '))
            mode = {'C': 'cold', 'R': 'capture', 'S': 'capture'}.get(arm[0], 'cut')
            self.assertEqual(self.invoke(), f'{arm} {mode} 20050\n')

    def test_invalid_framing_or_identity(self):
        for i, bad in enumerate(('replay31-v2', 'R1', 'A' * 64, sha('other fixture'), 'a' * 63,
                                 'g' * 64, sha('other render'), sha('other tokens'))):
            with self.subTest(field=i):
                fields = list(self.header)
                fields[i] = bad
                self.source.write_text(' '.join(fields) + '\n' + self.tokens)
                self.invoke(reject=True)
        for first in ('00', '-0', '+0', '0\t', ' 0', '0\n', '0\x00'):
            with self.subTest(first=first):
                self.source.write_text(self.raw.replace('\n0 ', '\n' + first + ' '))
                self.invoke(reject=True)
        for raw in ('', self.raw[:-1], self.raw[:-8] + '\n', self.raw + '0\n', self.raw + '0' * 150000):
            self.source.write_text(raw)
            self.invoke(reject=True)

    def test_rehashed_request_cannot_change_bound_tail_or_prefix(self):
        for pos in (0, replay.SPLIT - 1, replay.SPLIT, replay.TOTAL - 1):
            ids = list(self.ids)
            ids[pos] = 77
            self.source.write_text(' '.join((*self.header[:-1], replay.digest(ids))) + '\n' +
                                   ' '.join(map(str, ids)) + '\n')
            self.invoke(reject=True)

    def test_even_matching_hashes_do_not_authorize_invalid_ids(self):
        for token in (-1, replay.VOCAB, 2**40):
            ids = self.ids[:-1] + (token,)
            digest = replay.digest(ids)
            fixture = replay.digest(dict(plan=replay.PLAN_SHA256, ids=digest, render=self.header[6],
                                         split=replay.SPLIT, prefix=replay.digest(ids[:replay.SPLIT]),
                                         suffix=replay.digest(ids[replay.SPLIT:])))
            fields = (*self.header[:3], fixture, *self.header[4:7], digest)
            self.source.write_text(' '.join(fields) + '\n' + ' '.join(map(str, ids)) + '\n')
            self.invoke(reject=True)

    def test_private_modes_paths_and_file_types(self):
        link = self.parent / 'link'
        link.symlink_to(self.arm)
        ancestor = self.parent / 'ancestor'
        ancestor.symlink_to(self.parent)
        for path in ('', '.', str(self.arm) + '/.', self.arm / '..' / 'arm', link, ancestor / 'arm'):
            self.invoke(path=path, reject=True)
        for item, mode in ((self.arm, 0o750), (self.arm, 0o1700), (self.source, 0o640),
                           (self.source, 0o400), (self.source, 0o4600)):
            old = item.stat().st_mode
            item.chmod(mode)
            self.invoke(reject=True)
            item.chmod(old)
        other = self.parent / 'other'
        other.hardlink_to(self.source)
        self.invoke(reject=True)
        self.source.unlink()
        self.source.symlink_to(other)
        self.invoke(reject=True)
        self.source.unlink()
        os.mkfifo(self.source, 0o600)
        self.invoke(reject=True)

    def test_binary_digest_and_exclusive_publication(self):
        output = self.arm / 'suffix.sha256'
        self.invoke(output.name)
        self.assertEqual(output.stat().st_mode & 0o7777, 0o600)
        self.assertEqual(output.read_text(), hashlib.sha256(b'a\0b').hexdigest())
        self.invoke(output.name, reject=True)
        output.unlink()
        self.invoke(output.name, 'race', reject=True)
        self.assertEqual(output.read_bytes(), b'first')
        self.assertFalse((self.arm / 'suffix.sha256.part').exists())

    def test_stream_abort_and_short_write_leave_no_observation(self):
        output = self.arm / 'capture.bin'
        self.invoke(output.name, 'abort')
        self.invoke(output.name, 'limit', reject=True)
        self.assertEqual(set(self.arm.iterdir()), {self.source})
        self.invoke(output.name, 'stream')
        self.assertEqual(output.read_bytes(), b'abcdef')
        self.assertEqual(output.stat().st_mode & 0o7777, 0o600)

    def test_output_must_be_a_new_private_leaf(self):
        outside = self.parent / 'outside'
        for name in ('', '../outside', str(outside), 'input.txt', 'x.part'):
            self.invoke(name, reject=True)
        for path in (self.arm / 'window.json', self.arm / 'window.json.part'):
            path.symlink_to(outside)
            self.invoke('window.json', reject=True)
            self.assertTrue(path.is_symlink())
            path.unlink()
        self.assertFalse(outside.exists())
        self.assertEqual(self.source.read_text(), self.raw)


if __name__ == '__main__':
    unittest.main()
