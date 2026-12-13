"""AstroCave Processing: the companion that runs PixInsight for an AstroCave rig.

Install it on a computer with PixInsight (macOS or Linux), add the computer on the rig's page (Processing, in the left
column → Add a processing computer) and type the six-digit code when it asks. It then takes the rig's processing jobs: fetches
the frames, stacks and finishes them in PixInsight with AstroCave's presets, and puts the finished 16-bit TIF in the
rig's Gallery (and, if chosen, the working files on the NAS). Its key opens only processing on the rig.
"""
VERSION = "0.1.34"
