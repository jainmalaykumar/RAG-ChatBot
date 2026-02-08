from utils import load_config, PerformanceMonitor
from rag_engine import RAGChatbot
import copy


def run_test(cfg, label):
    bot = RAGChatbot(cfg)

    with PerformanceMonitor() as perf:
        bot.ask("Explain RAG briefly")

    return perf.latency, perf.ram


def main():
    base_cfg = load_config()

    # Baseline
    cfg1 = copy.deepcopy(base_cfg)
    cfg1["model"]["quantization"]["enabled"] = False

    # Optimized
    cfg2 = copy.deepcopy(base_cfg)
    cfg2["model"]["quantization"]["enabled"] = True

    print("\nRunning Baseline...")
    lat1, mem1 = run_test(cfg1, "Baseline")

    print("Running Optimized...")
    lat2, mem2 = run_test(cfg2, "Optimized")

    # Report
    print("\n========= REPORT =========")
    print(f"Baseline Latency : {lat1:.2f} ms")
    print(f"Optimized Latency: {lat2:.2f} ms")

    print(f"\nBaseline RAM : {mem1:.2f} MB")
    print(f"Optimized RAM: {mem2:.2f} MB")

    print("\nImprovement:")
    print(f"Latency ↓ {(lat1-lat2)/lat1*100:.1f}%")
    print(f"Memory ↓ {(mem1-mem2)/mem1*100:.1f}%")
    print("===========================")


if __name__ == "__main__":
    main()
