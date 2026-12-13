"""The processing advisor: the checks a person operating AstroCave's processing would do by hand, as a
host-free module of the processing companion:

  inventory.py  every object's usable hours by filter, exposure, gain and offset (one copy per exposure time stamp),
                what has been stacked already (the provenance beside each picture), and proposals for deeper
                multi-session pictures (never dual-band with broadband; groups too small to help left out, named)
  watch.py      the running work: stalls (status.json not updated), a NAS save that is slow vs stuck (its files
                growing or not), free space against the user's floor, a job reported failed whose picture is saved
  quality.py    a finished picture against its previous version: core blown to white, star width and colour, sky
  report.py     all of it in one report for the rig (the assistant reads it at /api/advisor), every picture with
                its full path, NAS folder and Gallery event
  runner.py     an approved proposal run as a multi-session stack (multi_stack.py) with PixInsight's one-at-a-time
                lock, and a failed NAS save retried on its own

What it never does (in code, not left to the AI): delete anything (finalize moves work folders to the Trash; the user
empties it), change the pipeline or a finishing recipe (it proposes), move a rig, or run a proposal the user has not
approved on the rig's page or the assistant's card.
"""
