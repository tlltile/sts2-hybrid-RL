# Local reference setup

The frozen simulator needs two different reference inputs. Exact Markdown supplies factory fallback definitions; typed metadata supplies static card properties. Source, generators and expected hashes are public. Game-derived inputs/outputs are not bundled or approved for public redistribution.

## Inputs and fields

| Input | Consumer / purpose | Scope |
|---|---|---|
| docs/CARDS_REFERENCE.md | cards/factory.py: ID, color, cost, type, rarity, target, keywords, tags, numeric Vars and Upgrade summaries | Exact 167,662 bytes; SHA256 fa437fef041e737c1ad5d212821a315a8054d0b9a1926c2be1fc3c3e3af84e60 |
| 579 Card C# files | reference_static_metadata.py parses base constructors/properties | Every filename/hash must match frozen_source.json for preparation or raw-reference mode |
| Matching CardPools files | generate_cards_reference.py derives color/pool membership | Needed to regenerate Markdown unless exact retained Markdown is supplied |
| Qualified JSON cache | card_reference_cache.py decodes typed static registry | Replaces runtime C# parsing on the demonstrated path; not Markdown |

The 23 typed fields cover identity, cost/type/target/rarity, keywords/tags, X/star costs, upgrade limit, generation eligibility, end-of-turn/block flags, orb/pool/library metadata, custom-playability/type/target flags and multiplayer constraints. No decompiled method bodies or prose descriptions are stored by the cache. Markdown also includes effect-source locators and upgrade summaries. A format change does not itself establish permission to redistribute game-derived contents.

Base/factory code consumes cached base metadata. Separate upgraded-metadata/dynamic-variable functions still read C# for source audits; this cache does not replace those audit utilities. The 579-file registry preserves exact support behavior; no smaller subset has been validated for arbitrary runs.

## Prepare from a matching local extraction

Use a legitimately acquired matching game installation and an extraction process permitted for your use. The project downloads no game binaries. [ILSpy's command-line tool](https://github.com/icsharpcode/ILSpy/tree/master/ICSharpCode.ILSpyCmd) supports -p and -o; with it installed, a local example is:

```powershell
ilspycmd -p -o .\local_runs\decompiled '<path-to-your-matching-sts2.dll>'
```

This extraction has not been replayed against a fresh installation here. Decompiler version, formatting and game patches can change raw C# hashes. A current Steam installation is not guaranteed to supply the frozen inputs. Do not normalize or edit extraction results to force a match; setup reports missing/extra/changed files and stops.

With the recorded Python environment active, from the repository root:

```powershell
python -I -B tools/setup_references.py --decompiled .\local_runs\decompiled --output .\local_runs\reference_setup --install
```

The extraction root must contain MegaCrit.Sts2.Core.Models.Cards and MegaCrit.Sts2.Core.Models.CardPools. Setup checks all 579 Card hashes and available launcher pins, invokes the existing generator, verifies the exact Markdown hash, and round-trips the typed cache against its fixed digest. It creates a new directory and installs Markdown exclusively; differing existing files are never overwritten. Generated references and local_runs/ are ignored by Git.

If exact retained Markdown is available, add --markdown followed by its path. It must match the same pinned bytes; this does not permit arbitrary data. Cache generation still checks the full Card corpus. Use a fresh output directory for another attempt.

Outputs are CARDS_REFERENCE.md, local-reference-cache.json and SETUP.json. Keep them local. Canonical rows SHA256: **4ea5c1a3258787d73f41b5c3999edefc70dcaef1dcb1f5873223c61095cddc82**. This is the rows digest, not the entire JSON file hash.

## Run without runtime C# files

After supplying checkpoints:

```powershell
python -I -B tools/checkpoints.py verify
python -B -c "import run_agent; run_agent.verify_sources(); print('Frozen source bytes verified')"
python -B run_agent.py --verify-models --model-format public
python -B run_agent.py --model-format public --root 1 --seed 42 --action-seed 42 --max-card-decisions 2 --card-reference-cache .\local_runs\reference_setup\local-reference-cache.json
```

Cache installation checks parser/Markdown/corpus bindings, fixed rows digest and typed round-trip. Existing source checks remain enabled, including exact Markdown. Once prepared, the cache works with no C# files in the runtime tree. Compatibility is limited to the tested registry interface and bounded integration path, not every mechanic, source audit or complete episode.

## Availability and rights boundary

- Public: source, generators, setup/verification tools, model identities, saved statistics and reports.
- Generated locally: exact Markdown and typed cache from matching external inputs; both remain game-derived.
- Not supplied: game assembly, decompiled Card/CardPools corpus, DLL/PCK assets or a public reference/cache download.
- Unresolved: access to a legitimate matching historical game/decompiler version for a new user, and permission for public redistribution of derived reference data.

A structured subset mainly containing enums, numbers and flags can reduce copied expression, but JSON conversion is not redistribution clearance. No public cache is proposed without a separate content/rights review. If matching inputs are unavailable, source inspection and saved statistics still work; faithful native execution remains blocked.
