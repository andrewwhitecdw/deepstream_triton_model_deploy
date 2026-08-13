import tensorflow.compat.v1 as tf1

from faster_rcnn_inception_v2 import export_nms_only


def test_module_imports_and_uses_tf1_symbols():
    """Verify the module can be imported under TF 2.x and uses tf1 symbols."""
    # ConfigProto must come from the v1 compat namespace, not bare tf.
    assert isinstance(export_nms_only.TfConfig, tf1.ConfigProto)
    # loadGraphDef relies on tf1.GraphDef(); importing proves it is reachable.
    assert hasattr(export_nms_only, "loadGraphDef")
