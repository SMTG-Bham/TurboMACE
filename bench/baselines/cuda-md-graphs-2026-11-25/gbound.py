"""#503 bounds for the two launch items: (1) the randn launch folded into k_md_pre saves at most its kernel's time in
the pre graph: time 200 x noise.normal_ (N atoms) captured in one graph against 200 x a 1-element add; (2) merging the
post graph with the next pre graph saves at most one graph launch: time A.replay(); B.replay() against AB.replay()
for two graphs of a few small kernels each. Prints 'BOUND_JSON {...}' (microseconds)."""
import json, sys, time
import torch

dev = torch.device("cuda")
n = int(sys.argv[1]) if len(sys.argv) > 1 else 135
gen = torch.Generator(device=dev).manual_seed(0)
noise = torch.zeros((n, 3), dtype=torch.float64, device=dev)
x = torch.zeros(1, dtype=torch.float64, device=dev)
side = torch.cuda.Stream()


def cap(fn):
    side.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    g.register_generator_state(gen)
    with torch.cuda.stream(side):
        fn()
        g.capture_begin()
        fn()
        g.capture_end()
    torch.cuda.current_stream().wait_stream(side)
    return g


def per_call(launch, reps=200):
    for _ in range(10):
        launch()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        launch()
    torch.cuda.synchronize()
    return 1e6 * (time.perf_counter() - t0) / reps


K = 200
g_rand = cap(lambda: [noise.normal_(0.0, 1.0, generator=gen) for _ in range(K)])
g_add = cap(lambda: [x.add_(1.0) for _ in range(K)])
t_rand, t_add = per_call(g_rand.replay) / K, per_call(g_add.replay) / K
small = lambda: [x.add_(1.0) for _ in range(6)]  # noqa: E731
ga, gb = cap(small), cap(small)
gab = cap(lambda: (small(), small()))
t_two = per_call(lambda: (ga.replay(), gb.replay()), 2000)
t_one = per_call(gab.replay, 2000)
print("BOUND_JSON " + json.dumps(dict(atoms=n, randn_us=round(t_rand, 3), add_us=round(t_add, 3),
                                      randn_minus_add_us=round(t_rand - t_add, 3), two_graphs_us=round(t_two, 3),
                                      one_graph_us=round(t_one, 3), launch_saved_us=round(t_two - t_one, 3))))
