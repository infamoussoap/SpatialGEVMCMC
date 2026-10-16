Frozen local numerical implementations

lrsol_asis_gev/ contains the complete median-reference blocked ASIS package.
JAXSpatialGEV/ contains the sparse CPU Laplace/MQ implementation. Their
Python sources were copied intact from the current developed packages.

bootstrap.py places this directory first on sys.path so fits and analysis
use these local sources. No package installation from the parent project
is required. Settings passed by the runners override generic sampler
defaults with six steps and pi/2 maximum total rotation in both blocks.
Every new fit saves a source snapshot and hashes of the local code it uses.
