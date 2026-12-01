"""Alternate warmed attention CUDA graphs; useful matmul FLOPs exclude padding."""
import statistics
import subprocess
import threading
import time


def measure(graphs, useful_flops, graph_repeats=20, peaks=(989,1979)):
    import torch
    samples=[]
    stop=threading.Event()
    def telemetry():
        while not stop.is_set():
            csv=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,power.draw,clocks.sm,temperature.gpu','--format=csv,noheader,nounits'],text=True)
            samples.append((time.time(),[float(x) for x in csv.strip().split(',')]))
            stop.wait(.5)
    monitor=threading.Thread(target=telemetry,daemon=True)
    monitor.start()
    def window(graph,seconds):
        startwall=time.time()
        elapsed_ms=0
        calls=0
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(10): graph.replay()
            b.record(); b.synchronize()
            elapsed_ms+=a.elapsed_time(b)
            calls+=10*graph_repeats
        endwall=time.time()
        rows=[s for ts,s in samples if startwall<=ts<=endwall]
        return dict(calls=calls,cuda_ms_per_call=elapsed_ms/calls,wall_s=endwall-startwall,
            wall_calls_per_s=calls/(endwall-startwall),
            mean_gpu_utilization=statistics.mean(r[0] for r in rows) if rows else None,
            mean_power_w=statistics.mean(r[1] for r in rows) if rows else None,
            mean_sm_clock_mhz=statistics.mean(r[2] for r in rows) if rows else None,
            max_temperature_c=max((r[3] for r in rows),default=None))
    try:
        warmups=[window(g,10) for g in graphs]
        results=[[],[]]
        for repeat in range(3):
            for index in ([0,1] if repeat%2==0 else [1,0]):
                r=window(graphs[index],10)
                r['useful_matmul_tflops']=useful_flops*r['wall_calls_per_s']/1e12
                r['matmul_mfu']=r['useful_matmul_tflops']/peaks[index]
                results[index].append(r)
        return dict(warmups=warmups,windows=results,useful_flops_per_call=useful_flops,peak_tflops=peaks,
                    convention='4*batch*query_heads*head_dim*visible_query_key_pairs; excludes softmax, bias, quantization and masked padding; wall-time denominator; fixed synthetic tensors and warm caches')
    finally:
        stop.set(); monitor.join(timeout=3)
