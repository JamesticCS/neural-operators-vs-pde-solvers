import numpy as np
import pytest
import torch

from pdebench.export_onnx import ExportableFNO
from pdebench.models import FNO1d
from pdebench.train import Surrogate


def surrogate(c=2, modes=12, n_check=None):
    torch.manual_seed(0)
    return Surrogate(FNO1d(c, c, width=16, modes=modes), [0.1] * c, [2.0] * c, [-0.3] * c, [0.5] * c).eval()


@pytest.mark.parametrize("n,modes", [(128, 16), (64, 33), (63, 40)])
def test_dft_rewrite_matches_fft_model(n, modes):
    s = surrogate(modes=modes)
    m = ExportableFNO(s, n).eval()
    x = torch.randn(3, 2, n)
    with torch.no_grad():
        np.testing.assert_allclose(m(x).numpy(), s(x).numpy(), atol=2e-5)


def test_onnx_runtime_matches_torch(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    s = surrogate()
    m = ExportableFNO(s, 128).eval()
    x = torch.randn(2, 2, 128)
    path = tmp_path / "fno.onnx"
    torch.onnx.export(m, (x,), str(path), input_names=["u0"], output_names=["uT"],
                      dynamic_axes={"u0": {0: "batch"}}, opset_version=17, dynamo=False)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    y = sess.run(None, {"u0": x.numpy()})[0]
    with torch.no_grad():
        np.testing.assert_allclose(y, s(x).numpy(), atol=2e-5)
