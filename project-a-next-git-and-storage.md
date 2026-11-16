# Project A: next instructions for Claude Code (2026-11-16)

Follows `project-a-m4-kickoff.md` and `PROJECT_LOG.md`. Tolga reviewed the log with Claude (chat). The log is accepted. Do these before the GPU run.

## 1. Git: commit and push (do first)
Tolga is creating a private GitHub repo. Ask him for its URL.
- Keep Wang's repo as remote `upstream` (commit `734ca65`). Add Tolga's repo as `origin`.
- Commit our work on top of upstream history. Keep upstream's `LICENSE` and add a README line crediting the source.
- Add a `.gitignore` before the first commit. Exclude: generated data, checkpoints and output folders, conda/env folders, `.DS_Store`, logs of raw training output, any token or key file.
- Do not commit data. It regenerates byte-identically from seed 42. Commit the generator and a checksum file (sha256 of each generated dataset) so a regeneration can be verified.
- Never commit secrets: Hugging Face token, vast.ai key, SSH keys. Check the staged diff for them before committing.
- Commit `PROJECT_LOG.md`, the brief files, and `project_a/`.
- Push. Then commit and push at the end of every stage from now on. Record this in the log's decisions.

## 2. Stricter resume check
The log reports eval loss 6.072 resumed vs 6.058 uninterrupted. Close, not exact. Find out why.
- After loading a checkpoint for resume, check that the optimizer state tensors (AdamW's running averages) and the scheduler step equal the saved ones exactly.
- Check whether data shuffle order and dropout randomness are restored on resume. If not, that explains the gap. Say so in the log.
- Report the result to Tolga. Do not change training behaviour to make resume bit-exact unless he asks.

## 3. Checkpoint storage (decided by Tolga, 2026-11-16)
Keep all 46 full checkpoints, with optimizer state (~54 GB), in a **private Hugging Face model repo**. Tolga's limit is 100 GB.
- Tolga logs in on the box himself (`huggingface-cli login`). Never write the token to a file in the repo.
- Upload each checkpoint as it is saved during training, not all at the end. A box failure then loses little.
- After the run, verify every checkpoint on Hugging Face (file list and sizes or hashes) before telling Tolga the box can be destroyed.
- Also upload the training log, the eval curves and the exact launch command.
- Write the upload script now and test it on a small dummy file once Tolga has logged in.

## 4. Corrections to carry forward
- The model has **97.8M parameters**, not ~60M. Blocks are 57.5M; the token table is 40.3M. Use this number in the wiki note and the experiment log.
- Why the table is large: the README sets `--model_name_or_path gpt2`, so the code loads GPT-2's tokenizer and config with 50,257 word rows, re-randomises the weights (`--init_weights`), and appends the entity and relation tokens (`--add_tokens`). The word rows are never used as inputs or targets. Leave them in for the replication.
- Add to the "Waiting on Yihong" list: for M2 and the L2 test, should the token table be cut to the real tokens only? The unused rows still get gradient through the softmax and get weight decay.
- For later analysis, save the list of real token ids (entities, relations, `</a>`) alongside the checkpoints.

## 5. Then continue the log's plan
Step 1 of the log's table (Tolga rents the box) is next. Update `PROJECT_LOG.md` when each item above is done.
