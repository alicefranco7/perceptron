import hashlib
import struct
import tempfile
import unittest
from pathlib import Path
from src.data import digits, noise_bank, read_idx, mnist_noise


class DataTests(unittest.TestCase):
    def test_exact_kit(self):
        samples = digits()
        self.assertEqual(len(set(tuple(x) for x, _ in samples)), 10)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'noise.csv'
            bank = noise_bank(samples, path)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                             'd97adfd269d80f913cc13d04e6e1d0128ff69c2d171dd9da8383dd4d90a7c313')
        for (d, p), copies in bank.items():
            self.assertEqual(len(copies), 50)
            for x in copies:
                self.assertEqual(sum(a != b for a,b in zip(samples[d][0], x)), round(48*p/100))

    def test_idx(self):
        labels = struct.pack('>2I', 2049, 2) + bytes([1, 9])
        self.assertEqual(read_idx(labels, 2, False), bytes([1, 9]))
        for bad in (labels[:-1], labels[:-1]+bytes([10]), labels[::-1], labels+b'0'):
            with self.assertRaises(ValueError):
                read_idx(bad, 2, False)
        with self.assertRaises(ValueError):
            read_idx(struct.pack('>4I', 2051, 1, 14, 56)+bytes(784), 1, True)

    def test_noise(self):
        x = bytes(range(196))*8
        noisy = mnist_noise(x)
        self.assertEqual(noisy, mnist_noise(x))
        for start in (0, 784):
            changes = [i for i in range(start, start+784) if noisy[i] != x[i]]
            self.assertEqual(len(changes), 78)
            self.assertTrue(all(x[i]+noisy[i] == 255 for i in changes))
