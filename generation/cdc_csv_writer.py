"""basf2 module writing the CDC hits of every event as rows of a CSV.

The columns and their meaning follow paper_dataset/cdchits.csv, so the data
stage (training/prepare_data.py) reads the output unchanged:

- cdchit_middle_x/y/z: midpoint of the hit's sense wire, (forward + backward) / 2,
  nominal geometry
- cdchit_wire, cdchit_layer (within the superlayer), cdchit_clayer (continuous,
  0-55), cdchit_superlayer, cdchit_tdc, cdchit_adc: from the CDCHit
- cdchit_mc_*: momentum and production vertex at production, and charge, of the
  MC particle related to the hit; zeros if there is none (noise, beam background)
- objidx: 1..N for the signal particles of the event, 0 for every other hit
- is_signal: objidx > 0
- evt_id: the basf2 event number

Truth matching:
- The CDC digitiser keeps one hit per wire, from the simulated hit first in
  time, and relates it to that hit's MC particle: the paper's "first hit in time".
- A negative relation weight marks a hit made by an unsaved secondary of that
  particle; it counts as a hit of the particle (basf2's MC matching does the same).
- Signal particle: primary, charged, with at least ``min_signal_hits`` hits.
  Hits of other particles keep their MC values but get objidx 0.
- Should two hits share a wire (only with background overlay), the earlier one
  (larger TDC count) is kept.

Rows are streamed to ``<path>.part``; ``publish`` renames it to ``<path>`` once
all events are written, so an interrupted job never leaves a file that looks
complete.
"""
import csv
import os

COLUMNS = [
    "cdchit_middle_x",
    "cdchit_middle_y",
    "cdchit_middle_z",
    "cdchit_wire",
    "cdchit_layer",
    "cdchit_clayer",
    "cdchit_superlayer",
    "cdchit_tdc",
    "cdchit_adc",
    "cdchit_mc_px",
    "cdchit_mc_py",
    "cdchit_mc_pz",
    "cdchit_mc_productionvertex_x",
    "cdchit_mc_productionvertex_y",
    "cdchit_mc_productionvertex_z",
    "cdchit_mc_charge",
    "objidx",
    "is_signal",
    "evt_id",
]
NO_MC = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def make_module(path, min_signal_hits=7):
    """The basf2 module; built in a function so this file imports without basf2."""
    import basf2
    from ROOT import Belle2

    class CDCHitCSVWriter(basf2.Module):
        def __init__(self):
            super().__init__()
            self.set_name("CDCHitCSVWriter")
            self.path = path
            self.counts = {"events": 0, "hits": 0, "signal_hits": 0, "signal_particles": 0, "shared_wire_dropped": 0}

        def initialize(self):
            self.hits = Belle2.PyStoreArray("CDCHits")
            self.hits.isRequired()
            self.event_meta = Belle2.PyStoreObj("EventMetaData")
            self.wire_mid = {}
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            self.handle = open(self.path + ".part", "w", newline="")
            self.writer = csv.writer(self.handle)
            self.writer.writerow(COLUMNS)

        def midpoint(self, clayer, wire):
            key = (clayer, wire)
            if key not in self.wire_mid:
                geo = Belle2.CDC.CDCGeometryPar.Instance()
                f = geo.wireForwardPosition(clayer, wire, 0)  # 0 = nominal (base) geometry
                b = geo.wireBackwardPosition(clayer, wire, 0)
                self.wire_mid[key] = ((f.X() + b.X()) / 2, (f.Y() + b.Y()) / 2, (f.Z() + b.Z()) / 2)
            return self.wire_mid[key]

        def event(self):
            # one hit per wire: keep the earliest (TDC counts down in time)
            by_wire = {}
            for hit in self.hits:
                key = (hit.getICLayer(), hit.getIWire())
                if key in by_wire:
                    self.counts["shared_wire_dropped"] += 1
                    if hit.getTDCCount() <= by_wire[key].getTDCCount():
                        continue
                by_wire[key] = hit

            # related particle per hit; hits per particle
            particle_of, n_hits, particles = {}, {}, {}
            for key, hit in by_wire.items():
                rels = hit.getRelationsFrom("MCParticles")
                if rels.size() == 0:
                    continue
                mcp = rels[0]
                index = mcp.getArrayIndex()
                particle_of[key] = index
                particles[index] = mcp
                n_hits[index] = n_hits.get(index, 0) + 1

            signal = sorted(
                i for i, mcp in particles.items()
                if mcp.hasStatus(Belle2.MCParticle.c_PrimaryParticle)
                and mcp.getCharge() != 0
                and n_hits[i] >= min_signal_hits
            )
            objidx = {index: k + 1 for k, index in enumerate(signal)}
            mc_values = {}
            for index, mcp in particles.items():
                p, v = mcp.getMomentum(), mcp.getProductionVertex()
                mc_values[index] = (p.X(), p.Y(), p.Z(), v.X(), v.Y(), v.Z(), float(mcp.getCharge()))

            evt_id = self.event_meta.getEvent()
            for key, hit in by_wire.items():
                index = particle_of.get(key)
                obj = objidx.get(index, 0)
                self.writer.writerow(
                    [
                        *self.midpoint(*key),
                        key[1],
                        hit.getILayer(),
                        key[0],
                        hit.getISuperLayer(),
                        hit.getTDCCount(),
                        hit.getADCCount(),
                        *(mc_values[index] if index is not None else NO_MC),
                        float(obj),
                        obj > 0,
                        evt_id,
                    ]
                )
                self.counts["signal_hits"] += obj > 0
            self.counts["events"] += 1
            self.counts["hits"] += len(by_wire)
            self.counts["signal_particles"] += len(signal)

        def terminate(self):
            # renaming to the final name is left to the steering script, after it has
            # checked that every event was processed (basf2 also terminates on Ctrl-C)
            self.handle.close()
            basf2.B2INFO(f"CDCHitCSVWriter: {self.counts}")

        def publish(self, expected_events):
            """Give the CSV its final name if all expected events were written."""
            if self.counts["events"] != expected_events:
                raise RuntimeError(
                    f"{self.path}: {self.counts['events']} of {expected_events} events written; "
                    f"leaving {self.path}.part in place"
                )
            os.replace(self.path + ".part", self.path)

    return CDCHitCSVWriter()
