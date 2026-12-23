import torch
import platform

import heat as ht
import numpy as np
from heat.testing.basic_test import TestCase


class TestOperations(TestCase):
    def test___binary_bit_op_broadcast(self):
        # broadcast without split
        left_tensor = ht.ones((4, 1), dtype=ht.int32)
        right_tensor = ht.ones((1, 2), dtype=ht.int32)
        result = left_tensor & right_tensor
        self.assertEqual(result.shape, (4, 2))
        result = right_tensor & left_tensor
        self.assertEqual(result.shape, (4, 2))

        # broadcast with split=0 for both operants
        left_tensor = ht.ones((4, 1), split=0, dtype=ht.int32)
        right_tensor = ht.ones((1, 2), split=0, dtype=ht.int32)
        result = left_tensor | right_tensor
        self.assertEqual(result.shape, (4, 2))
        result = right_tensor | left_tensor
        self.assertEqual(result.shape, (4, 2))

        # broadcast with split=1 for both operants
        left_tensor = ht.ones((4, 1), split=1, dtype=ht.int32)
        right_tensor = ht.ones((1, 2), split=1, dtype=ht.int32)
        result = left_tensor ^ right_tensor
        self.assertEqual(result.shape, (4, 2))
        result = right_tensor ^ left_tensor
        self.assertEqual(result.shape, (4, 2))

        # broadcast with split=1 for second operant
        left_tensor = ht.ones((4, 1), dtype=ht.int32)
        right_tensor = ht.ones((1, 2), split=1, dtype=ht.int32)
        result = left_tensor & right_tensor
        self.assertEqual(result.shape, (4, 2))
        result = right_tensor & left_tensor
        self.assertEqual(result.shape, (4, 2))

        # broadcast with split=0 for first operant
        left_tensor = ht.ones((4, 1), split=0, dtype=ht.int32)
        right_tensor = ht.ones((1, 2), dtype=ht.int32)
        result = left_tensor | right_tensor
        self.assertEqual(result.shape, (4, 2))
        result = right_tensor | left_tensor
        self.assertEqual(result.shape, (4, 2))

        # broadcast with unequal dimensions and one splitted tensor
        left_tensor = ht.ones((2, 4, 1), split=0, dtype=ht.int32)
        right_tensor = ht.ones((1, 2), dtype=ht.int32)
        result = left_tensor ^ right_tensor
        self.assertEqual(result.shape, (2, 4, 2))
        result = right_tensor ^ left_tensor
        self.assertEqual(result.shape, (2, 4, 2))

        # broadcast with unequal dimensions, a scalar, and one splitted tensor
        left_scalar = ht.np.int32(1)
        right_tensor = ht.ones((1, 2), split=0, dtype=ht.int32)
        result = ht.bitwise_or(left_scalar, right_tensor)
        self.assertEqual(result.shape, (1, 2))
        result = right_tensor | left_scalar
        self.assertEqual(result.shape, (1, 2))

        # broadcast with unequal dimensions and two splitted tensors
        left_tensor = ht.ones((4, 1, 3, 1, 2), split=2, dtype=torch.uint8)
        right_tensor = ht.ones((1, 3, 1), split=0, dtype=torch.uint8)
        result = left_tensor & right_tensor
        self.assertEqual(result.shape, (4, 1, 3, 3, 2))
        result = right_tensor & left_tensor
        self.assertEqual(result.shape, (4, 1, 3, 3, 2))

        with self.assertRaises(TypeError):
            ht.bitwise_and(ht.ones((1, 2)), "wrong type")
        if ht.MPI_WORLD.size > 1:
            with self.assertRaises(NotImplementedError):
                ht.bitwise_or(
                    ht.ones((1, 2), dtype=ht.int32, split=0),
                    ht.ones((1, 2), dtype=ht.int32, split=1),
                )

        a = ht.ones((4, 4), split=None)
        b = ht.zeros((4, 4), split=0)
        self.assertTrue(ht.equal(a * b, b))
        self.assertTrue(ht.equal(b * a, b))
        self.assertTrue(ht.equal(a[0] * b[0], b[0]))
        self.assertTrue(ht.equal(b[0] * a[0], b[0]))
        self.assertTrue(ht.equal(a * b[0:1], b))
        self.assertTrue(ht.equal(b[0:1] * a, b))
        self.assertTrue(ht.equal(a[0:1] * b, b))
        self.assertTrue(ht.equal(b * a[0:1], b))

        if ht.MPI_WORLD.size > 1:
            c = ht.array([1, 2, 3, 4], comm=ht.MPI_SELF)
            with self.assertRaises(NotImplementedError):
                b + c
            with self.assertRaises(NotImplementedError):
                a.resplit(1) * b
        # skip tests on arm64 architecture
        if platform.machine() != "arm64":
            with self.assertRaises(TypeError):
                ht.minimum(a, np.float128(1))
            with self.assertRaises(TypeError):
                ht.minimum(np.float128(1), a)
        with self.assertRaises(ValueError):
            a[2:] * b

    def test___reduce_op_all_axes_explicit(self):
        # reducing over every axis given explicitly must give a 0-d result locally as well,
        # otherwise the local tensor no longer matches the global shape
        data = np.arange(24, dtype=np.float32).reshape(2, 3, 4) - 7
        for split in (None, 0, 1, 2):
            x = ht.array(data, split=split)
            for op, np_op in (
                (ht.sum, np.sum),
                (ht.prod, np.prod),
                (ht.max, np.max),
                (ht.min, np.min),
            ):
                for axis in ((0, 1, 2), (2, 0, 1)):
                    res = op(x, axis=axis)
                    expected = np_op(data, axis=axis)
                    self.assertEqual(res.shape, ())
                    self.assertEqual(res.lshape, ())
                    self.assertIsNone(res.split)
                    self.assertTrue(np.allclose(res.numpy(), expected))
                    # keepdims=True is unaffected
                    res_kd = op(x, axis=axis, keepdims=True)
                    self.assertEqual(res_kd.shape, (1, 1, 1))
                    self.assertEqual(res_kd.lshape, (1, 1, 1))
            for op, np_op in ((ht.any, np.any), (ht.all, np.all)):
                res = op(x > 0, axis=(0, 1, 2))
                self.assertEqual(res.shape, ())
                self.assertEqual(res.lshape, ())
                self.assertEqual(res.item(), np_op(data > 0))

            # the 0-d result must broadcast like a scalar in later operations
            m = ht.sum(ht.array(data[0], split=None if split is None else 0), axis=(0, 1))
            v = ht.arange(5, dtype=ht.float32, split=0 if split is not None else None)
            res = v / m
            expected = np.arange(5, dtype=np.float32) / data[0].sum()
            self.assertEqual(res.shape, (5,))
            self.assertEqual(res.split, v.split)
            self.assertEqual(res.lshape, v.lshape)
            self.assertTrue(np.allclose(res.numpy(), expected))
