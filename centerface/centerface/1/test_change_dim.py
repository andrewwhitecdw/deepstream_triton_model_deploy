import unittest

import onnx
from change_dim import update_dim


class TestUpdateDim(unittest.TestCase):
    def _make_model(self, input_shape, output_shape):
        input_info = onnx.helper.make_tensor_value_info(
            "input", onnx.TensorProto.FLOAT, input_shape
        )
        output_info = onnx.helper.make_tensor_value_info(
            "output", onnx.TensorProto.FLOAT, output_shape
        )
        node = onnx.helper.make_node("Identity", ["input"], ["output"])
        graph = onnx.helper.make_graph([node], "test", [input_info], [output_info])
        return onnx.helper.make_model(
            graph, opset_imports=[onnx.helper.make_opsetid("", 13)]
        )

    def test_updates_expected_dimensions(self):
        model = self._make_model([1, 3, 224, 224], [1, 1, 56, 56])
        update_dim(model)

        in_dims = model.graph.input[0].type.tensor_type.shape.dim
        self.assertEqual(in_dims[0].dim_value, -1)
        self.assertEqual(in_dims[1].dim_value, 3)
        self.assertEqual(in_dims[2].dim_value, -1)
        self.assertEqual(in_dims[3].dim_value, -1)

        out_dims = model.graph.output[0].type.tensor_type.shape.dim
        self.assertEqual(out_dims[0].dim_value, -1)
        self.assertEqual(out_dims[1].dim_value, 1)
        self.assertEqual(out_dims[2].dim_value, -1)
        self.assertEqual(out_dims[3].dim_value, -1)

    def test_missing_input_raises(self):
        model = self._make_model([1, 3, 224, 224], [1, 1, 56, 56])
        del model.graph.input[:]
        with self.assertRaisesRegex(ValueError, "no inputs"):
            update_dim(model)

    def test_input_too_few_dimensions_raises(self):
        model = self._make_model([1, 3], [1, 1, 56, 56])
        with self.assertRaisesRegex(
            ValueError, "Input tensor must have at least 4 dimensions"
        ):
            update_dim(model)

    def test_output_too_few_dimensions_raises(self):
        model = self._make_model([1, 3, 224, 224], [1, 1])
        with self.assertRaisesRegex(
            ValueError, "Output tensor must have at least 4 dimensions"
        ):
            update_dim(model)


if __name__ == "__main__":
    unittest.main()
