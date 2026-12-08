"""Vertex AI Pipelines (KFP v2) definition: train -> gate -> register in one governed run.

Compile:   python pipelines/vertex_pipeline.py          (writes td_train_pipeline.json)
Submit:    from google.cloud import aiplatform
           aiplatform.init(project=..., location=...)
           aiplatform.PipelineJob(display_name="td-train", template_path="td_train_pipeline.json",
                                  pipeline_root="gs://<bucket>/pipeline-root").submit()

`tdmodel train --strict` exits non-zero when the promotion gates fail, which fails the pipeline
step, so a model that does not pass never becomes champion. Compile-checked only: submitting
needs a GCP project, an MLflow server reachable from Vertex, and the image pushed to Artifact
Registry.
"""
import os

from kfp import compiler, dsl

IMAGE = os.getenv("TD_IMAGE", "asia-southeast1-docker.pkg.dev/PROJECT/REPO/tdmodel:latest")


@dsl.container_component
def train_and_gate(config: str, tracking_uri: str):
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["tdmodel", "train"],
        args=["--config", config, "--tracking-uri", tracking_uri, "--strict"],
    )


@dsl.pipeline(name="td-train-and-gate", description="Train, evaluate on a time split, gate, register.")
def td_pipeline(
    config: str = "configs/default.yaml",
    tracking_uri: str = "http://mlflow.mlflow.svc:5000",
):
    train_and_gate(config=config, tracking_uri=tracking_uri).set_cpu_limit("2").set_memory_limit("4G")


if __name__ == "__main__":
    compiler.Compiler().compile(td_pipeline, package_path="td_train_pipeline.json")
    print("Wrote td_train_pipeline.json")
