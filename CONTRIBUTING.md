# Contributing to saxpy

saxpy has one maintainer, [Pavel Senin](https://github.com/seninp), who answers as time allows.
Bug reports, questions and pull requests are welcome.

## Questions and problems

Open an [issue](https://github.com/seninp/saxpy/issues) to report a bug, ask a question or
propose a change. Issues are the only support channel. For security vulnerabilities, do not open
a public issue; follow [SECURITY.md](https://github.com/seninp/saxpy/blob/master/SECURITY.md).

A bug report needs:

- the saxpy, Python and NumPy versions and the operating system
  (`python -c "import saxpy; print(saxpy.__version__)"` prints the first);
- a short script that shows the problem, with its data or with the seed that generates the data;
- what you got and what you expected.

saxpy is meant to give the same results as the Java and R implementations where the README's
[Cross-implementation alignment](https://github.com/seninp/saxpy#cross-implementation-alignment)
section says so. A difference in those results is a bug: report it with the version of the
other implementation.

## Pull requests

Fork the repository, branch from `master`, and open the pull request against `master`. The
README's [Development](https://github.com/seninp/saxpy#development) section has the commands that
set up the environment, run the tests, and lint, format and type-check the code. Continuous
integration (`.github/workflows/build.yml`) runs the tests, the linter, a format check and the
type check on every pull request, on Linux, macOS and Windows; the maintainer must approve a
first-time contributor's run before it starts.

A pull request needs:

- a test for a change in behaviour; a bug fix needs a test that fails without the fix;
- an entry under `## [Unreleased]` in `CHANGELOG.md`, in the section that fits (`Results change`,
  `Now an error`, `Added`, `Deprecated`, `Interface changes`, `Performance`, `Fixes` or `Other`;
  add the heading if it is missing);
- a description that says whether any result differs from the last release and, if none should,
  how you checked.

Open an issue before writing code for a new feature or for a change in results (a SAX word, a
discord, a grammar or a classification that differs from the last release). A result that the
README's Cross-implementation alignment section gives as the same in the Java and R
implementations must stay the same in all three;
[jmotif-conformance](https://github.com/jMotif/jmotif-conformance) holds the expected values.

Scripts in `benchmarks/` generate the README blocks between `<!-- …:start -->` and
`<!-- …:end -->` comments; do not edit those blocks by hand. If your change affects a generated
block, say so in the pull request.

## License

saxpy is licensed under [GPL-2.0-only](https://github.com/seninp/saxpy/blob/master/LICENSE).
Contributions are accepted under the same license.
