# Security

Report security issues privately to the repository owner. Include the affected commit, impact and a minimal example with synthetic data. Remove credentials, original images and private logs from the report.

The evidence selector sends images and prompts to the endpoint configured in `selector_api.base_url`. Use an endpoint authorized to process the dataset. Load PyTorch checkpoints only from trusted sources.
