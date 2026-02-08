import yaml, time, psutil, os

def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


class PerformanceMonitor:

    def __enter__(self):
        self.proc = psutil.Process(os.getpid())
        self.start_time = time.perf_counter()
        self.start_ram = self.proc.memory_info().rss
        return self

    def __exit__(self, *args):
        end_time = time.perf_counter()
        end_ram = self.proc.memory_info().rss

        self.latency = (end_time - self.start_time) * 1000
        self.ram = (end_ram - self.start_ram) / (1024**2)
