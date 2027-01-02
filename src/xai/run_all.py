"""Run every B1/B3 XAI analysis and write all tables, HTML explanations and figures."""
import time

import b1_lime
import b3_eli5
import visualizations


def main():
    t0 = time.time()
    b1_lime.run()
    print(f"B1 done in {time.time() - t0:.1f}s", flush=True)
    t1 = time.time()
    b3_eli5.run()
    print(f"B3 done in {time.time() - t1:.1f}s", flush=True)
    visualizations.plot_all()
    print(f"All XAI artifacts generated in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
