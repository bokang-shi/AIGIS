"""Small offline contract checks for a prepared H packet. No training, fitted models or assays."""
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from research.phase22.studies.ranking.portable.raw_h22 import _molecular, read_offers


class TestRawHFields(unittest.TestCase):
    def setUp(self):
        self.axis = np.arange(2117, dtype='i4')
        self.fields = dict(q=np.array([0], dtype='i8'), axis=self.axis,
                           text=np.array(['CCO']), ids=self.axis[None, :72],
                           initial=self.axis[None, :10], logit=np.zeros((1, 72, 2, 4), 'f'))

    def test_one_valid_packet(self):
        q, text, ids, probabilities, before = _molecular(self.fields, self.axis, False)
        self.assertEqual(text, ['CCO'])
        self.assertEqual(probabilities.shape, (1, 72, 2, 3))
        np.testing.assert_array_equal(before, self.fields['initial'])
        self.assertTrue((probabilities == .5).all())
        self.assertEqual((len(q), ids.shape), (1, (1, 72)))

    def test_refuse_wrong_offer(self):
        invalid = [dict(peer=np.array([0])), dict(axis=self.axis[::-1]),
                   dict(q=np.array([-1])), dict(logit=np.zeros((1, 72, 3))),
                   dict(initial=np.zeros((1, 10), int)), dict(text=np.array([''])),
                   dict(ids=np.zeros((1, 72), int)),
                   dict(logit=np.full((1, 72, 2, 4), np.nan))]
        for changes in invalid:
            with self.subTest(reason=tuple(changes)), self.assertRaises(ValueError):
                _molecular(dict(self.fields, **changes), self.axis, False)
        with self.assertRaises(ValueError):
            _molecular(self.fields, self.axis, True)

    def test_padding_is_explicit(self):
        fields = dict(self.fields, ids=self.fields['ids'].copy())
        fields['ids'][0, -1] = -1
        _molecular(fields, self.axis, False)
        fields['logit'][0, -1] = 1.
        with self.assertRaises(ValueError):
            _molecular(fields, self.axis, False)

    def test_digest_and_object_arrays(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'tiny.npz'
            np.savez(path, **self.fields)
            token = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(set(read_offers(path, token)), set(self.fields))
            with self.assertRaises(ValueError):
                read_offers(path, '0' * 64)
            np.savez(path, text=np.array(['CCO'], dtype=object))
            with self.assertRaises(ValueError):
                read_offers(path, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    unittest.main()
