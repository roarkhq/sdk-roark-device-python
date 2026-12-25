# Security Policy

## Reporting a vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities.

Report security issues privately by either:

- Opening a [private security advisory](https://github.com/roarkhq/sdk-roark-device-python/security/advisories/new) on this repository, **or**
- Emailing **security@roark.ai**

Include as much detail as possible: affected versions, reproduction steps, and any proof-of-concept code. We will acknowledge receipt within 2 business days and aim to provide a remediation timeline within 5 business days.

## Supported versions

Only the latest minor release on PyPI receives security fixes.

## Scope

This policy covers the `roark-device` package published from this repository. For vulnerabilities in the Roark platform itself, please email security@roark.ai directly.

## Notes for device owners

- The device holds a Roark API key. Give it a key with only the "Start conversations" permission, keep it in an environment file readable only by the service (`chmod 600`), and revoke it in Roark if the device is lost.
- Device tools (once live) run code on your device with arguments chosen by the agent. Treat those arguments as untrusted input, the same as any other request from the network.
