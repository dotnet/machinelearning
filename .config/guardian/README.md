# Guardian suppressions

The official build runs Guardian security tools, including BinSkim, against the
packaged product binaries. Guardian reads `.gdnsuppress` and suppresses only the
findings whose tool, rule, target, and generated fingerprints match an entry in
that file.

The file does not disable BinSkim or exclude these binaries from scanning. A
changed binary or finding produces a different fingerprint and must be reviewed
again.

The current entries cover native binaries redistributed from Intel packages or
the team-owned `MlNetMklDeps` package. These binaries are produced outside this
repository, so their compiler and linker options cannot be changed by the
ML.NET build. First-party ML.NET binaries must not be added to this suppression
file.

Remove the corresponding entries when these dependencies are replaced with
BinSkim-compliant builds.
