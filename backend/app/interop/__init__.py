"""Item 22 -- hospital record interoperability: FHIR and HL7 v2.

Built without a FHIR or HL7 library. Both formats are constructed here as plain
dictionaries and plain text so that every field this project emits into a
hospital record system is visible in this repository and assertable by its test
suite. A library would hide the mapping, and the mapping is the part that carries
a clinical claim.
"""
