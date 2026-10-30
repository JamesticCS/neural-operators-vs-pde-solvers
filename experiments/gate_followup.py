"""Follow-up on the three gate misses: capacity (FNO-16) or optimisation (U-Net)?"""
from pdebench.train import train

cases = [
    ("wave", "fno", 3e-4, {"modes": 64}, 2000, 0),
    ("burgers_inviscid", "fno", 3e-4, {"modes": 64}, 2000, 0),
    ("advection", "unet", 1e-2, None, 2000, 1),   # other seed
    ("advection", "unet", 1e-2, None, 6000, 0),   # longer
    ("advection", "unet", 1e-3, None, 2000, 0),   # lower lr
]
for pde, model, lr, kw, epochs, seed in cases:
    info = train(pde, model, seed=seed, n_train=64, epochs=epochs, batch_size=64, lr=lr, model_kwargs=kw, verbose=False)
    print(f"{pde:17s} {model} {kw or ''} lr {lr:g} steps {epochs} seed {seed}: train {info['history'][-1]['train']:.2e}", flush=True)
