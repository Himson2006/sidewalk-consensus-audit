"""Section 9.2: the same calibration comparison, on the label crops.

Section 9's metadata model stands in for the computer-vision models the platform
actually trains. This replaces the stand-in with the real thing: Sidewalk
publishes crops for four label types, and the four regimes rerun on them
unchanged.

Needs a GPU and about 8.5 GB of crops. Nothing else here does.
"""
