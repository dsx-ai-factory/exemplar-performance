# GLM-5.3 Flash AgentX on GB300

Run the NVFP4 model with SGLang on one four-GPU GB300 node. The recipes reproduce the serving configurations from the InferenceX GB300 aggregated workload and use the AgentX Weka traces.

The recipes cover concurrency 1, 4, 8, 16, 24, and 32 using GPU KV cache, and 40, 44, and 48 using CPU HiCache. Each run uses synthetic speculative-decoding acceptance length 3.6 to match the InferenceX launcher settings. These are benchmark settings rather than measured acceptance rates.

Install `inference_glm53flash_agentx_agg_gb300` with LLMB on a GB300 Slurm cluster. Metadata pins the model, dataset, container, and SRT-Slurm. The setup prepares a Hugging Face dataset cache. Compute nodes need network access to install AgentX and its dependencies at benchmark startup.

From the installation directory, submit the default concurrency-1 point:

```bash
./llmb-run submit -w inference_glm53flash_agentx_agg_gb300 -s 320b -d nvfp4 --scale 4
```

For another point, set the recipe path before submission:

```bash
RUN_CONF_AGENTX_RECIPE=recipes/glm53flash-agentx-gb300-c32.yaml \
  ./llmb-run submit -w inference_glm53flash_agentx_agg_gb300 -s 320b -d nvfp4 --scale 4
```

Each submission runs one concurrency for one hour. LLMB prints the job ID and output directory; AgentX artifacts and logs are under its `logs/agentx` directory. The HiCache points require sufficient host memory. Post-processing and reporting are not yet included.
