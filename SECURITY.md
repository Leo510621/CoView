# Security and sensitive material

This is a private research repository. No supported production release or security response service is declared. The recovered GPU dependency stack has not been revalidated by the recovery process.

## Reporting a problem

Send a sensitive report directly to the repository owner through an established private channel. If GitHub private vulnerability reporting is enabled for this repository, it may also be used. Do not open a public issue containing credentials, private data, or an exploitable service endpoint.

Include the affected commit, relevant module, a minimal reproduction using synthetic inputs, and the observed impact. Redact credentials and identifying data from logs. Ordinary nonsensitive bugs can be reported in the private repository's issue tracker.

## Material excluded from Git

Keep API keys and tokens, `.env` files, private keys, original datasets and images, model weights, training checkpoints, and raw run logs outside the repository. Supply secrets through the runtime environment. Test data should be synthetic or explicitly cleared for inclusion.

If a credential was committed, revoke or rotate it before addressing repository history. Deleting it in a later commit does not remove it from earlier commits. Coordinate any history rewrite with the repository owner so recovery branches and other clones are handled deliberately.

## Runtime boundaries

The selector sends images and prompts to the endpoint configured in `selector_api`; review that endpoint and its access controls before using private data. Historical selector scripts and experiment configurations contain original host paths and must be reviewed before execution.

Training launchers create subprocesses and write run artifacts. Checkpoints can include PyTorch serialized state; load only trusted artifacts with established provenance. The repository's audit and completion receipts help assess run history but are not cryptographic signatures or a security certification. See [runtime reconstruction](docs/runtime-reconstruction.md) for prerequisites and command side effects.
