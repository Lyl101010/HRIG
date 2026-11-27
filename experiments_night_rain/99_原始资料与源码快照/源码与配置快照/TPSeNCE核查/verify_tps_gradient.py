"""Execute the released TPS loss in a small CPU autograd check; no model training."""
from pathlib import Path
import ast
import copy
import json
import sys
import warnings
from types import SimpleNamespace

# Use existing CPU PyTorch; optional NumPy is not needed for this check.
sys.path.append(r"C:\Users\liyilin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\Lib\site-packages")
sys.modules["numpy"] = None
warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch

root = Path(__file__).resolve().parent
source = root / "TPSeNCE" / "models" / "cut_model.py"
tree = ast.parse(source.read_text(encoding="utf-8"))
method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "compute_T_loss")
def compile_method(remove_detach=False):
    node = copy.deepcopy(method)
    if remove_detach:
        for n in ast.walk(node):
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "fake" for t in n.targets):
                n.value = ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()), attr="fake_B", ctx=ast.Load())
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    ns = {"torch": torch}
    exec(compile(module, str(source), "exec"), ns)
    return ns["compute_T_loss"]

def run(remove_detach):
    theta = torch.tensor(2.0, requires_grad=True)
    fake = theta.expand(1, 1, 2, 2)
    discriminator = torch.nn.Conv2d(1, 1, kernel_size=1, bias=False)
    with torch.no_grad():
        discriminator.weight.fill_(1.0)
    discriminator.requires_grad_(False)
    obj = SimpleNamespace(
        fake_B=fake, real_A=torch.zeros_like(fake), real_B=torch.ones_like(fake),
        netD=discriminator,
        opt=SimpleNamespace(lambda_TRI=1.0, lambda_PTL=0.0, lambda_TRP=0.0),
    )
    tps = compile_method(remove_detach)(obj)
    tps_gradient = None
    if tps.requires_grad:
        tps_gradient = float(torch.autograd.grad(tps, theta, retain_graph=True)[0])
    base_loss = fake.square().mean()
    combined_gradient = float(torch.autograd.grad(base_loss + tps, theta)[0])
    return {"tps_value": float(tps.detach()), "tps_requires_grad": tps.requires_grad,
            "tps_gradient_to_generator_scalar": tps_gradient,
            "combined_gradient_to_generator_scalar": combined_gradient}

result = {
    "source_repository": "https://github.com/ShenZheng2000/TPSeNCE",
    "source_commit": "d0b8e765d3fe95288f5697ff4779441042b9abb6",
    "source_method_start_line": method.lineno,
    "pytorch": torch.__version__,
    "device": "cpu",
    "scope": "Released compute_T_loss method, simplified frozen discriminator, synthetic tensors; not full training or GPU benchmarking",
    "original": run(False), "remove_detach_in_memory_only": run(True),
}
assert not result["original"]["tps_requires_grad"]
assert result["original"]["combined_gradient_to_generator_scalar"] == 4.0
assert result["remove_detach_in_memory_only"]["tps_gradient_to_generator_scalar"] == 2.0
(root / "tps_gradient_check.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))

