# Security

Please do not describe a vulnerability in a public issue.

Use **Report a vulnerability** on the [Security tab](https://github.com/luckynick/calls-ai-summary/security). If the button is not there, open an issue that only asks for a private contact, with no details.

Fixes go to the latest version on `main`.

Especially worth reporting:

- a way for audio, transcripts or keys to go somewhere the README does not mention
- a way for a transcript or a `call.yaml` to run commands or make Claude use tools
- a way for private files from `calls/` to end up in git or in a built package

If you leaked a recording or a key yourself, revoke the key first. Deleting a file in a new commit does not remove it from git history.
