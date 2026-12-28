# Security Policy

## Supported versions

Security fixes go into the latest release of `saxpy` on PyPI and the `master` branch.
Older releases are not patched.

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub:
**Security → Report a vulnerability** on
<https://github.com/seninp/saxpy/security/advisories/new>,
or by email to seninp@gmail.com.

Do not open a public issue or pull request for security problems.

Give the saxpy, Python, NumPy, SciPy and scikit-learn versions, a short reproducer, what
happened, and the impact you see.

## Scope

The `saxpy` package makes no network or subprocess calls and does not evaluate or unpickle its
input; it reads only the text files a caller names (`load_ucr_data`, deprecated `read_ucr_data`).
In scope: input handling, memory or time well beyond the cost the README documents, and the build
and release of the package. The scripts in `benchmarks/` are not part of the package.
