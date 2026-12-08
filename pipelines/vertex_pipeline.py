"""Compile a Vertex training pipeline; cloud submission requires configured GCP resources."""
import os

from kfp import compiler, dsl

IMAGE = os.getenv("TD_IMAGE", "asia-southeast1-docker.pkg.dev/PROJECT/REPO/tdmodel:latest")


@dsl.container_component
def train_and_gate(config: str):
    return dsl.ContainerSpec(image=IMAGE, command=["tdmodel", "train"],
                             args=["--config", config])


@dsl.pipeline(name="td-train-and-gate")
def td_pipeline(config: str = "configs/gcp.yaml"):
    train_and_gate(config=config).set_cpu_limit("2").set_memory_limit("4G")


if __name__ == "__main__":
    compiler.Compiler().compile(td_pipeline, package_path="td_train_pipeline.json")
    print("Wrote td_train_pipeline.json")
