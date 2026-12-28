"""Tar opp NRK Nyheter hver morgen i biter som Alexa kan spille.

Alexa godtar SSML <audio> bare som MPEG 2 mp3, 48 kbps, 16 kHz og under 240
sekunder per kommando, så opptaket lagres som biter på 225 sekunder. Når
opptaket er ferdig settes openHAB-itemet Nyheter_biter til en JSON-liste som
regelen i openHAB bruker for å spille bitene i rekkefølge.

Miljøvariabler:

* NYHETER_OUTDIR: mappen bitene skrives til (standard /var/www/html)
* NYHETER_BASEURL: URL (https, uten innlogging, nåbar for Alexa) til samme mappe
* NYHETER_STREAM: strøm-URL å ta opp fra
"""

import asyncio
import csv
import datetime
import json
import os
import shutil
import tempfile
from pathlib import Path

import pyrotun

logger = pyrotun.getLogger(__name__)

STREAM_URL = "https://cdn0-47115-liveicecast0.dna.contentdelivery.net/nyheter_mp3_h"
DURATION = "00:15:00"
CHUNK_SECONDS = 225
PREFIX = "nrk-nyheter"
ITEM = "Nyheter_biter"


async def record_chunks(stream: str, outdir: Path, duration: str = DURATION):
    """Tar opp stream til biter i outdir. Returnerer liste av (filnavn, sekunder)."""
    outdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=outdir, prefix=".nyheter-") as tmp:
        tmpdir = Path(tmp)
        process = await asyncio.create_subprocess_exec(
            "ffmpeg",
            *("-hide_banner", "-loglevel", "warning", "-y", "-t", duration),
            *("-i", stream),
            *("-map", "0:a", "-c:a", "libmp3lame", "-b:a", "48k"),
            *("-ar", "16000", "-ac", "1"),
            *("-f", "segment", "-segment_time", str(CHUNK_SECONDS)),
            *("-reset_timestamps", "1"),
            *("-segment_list", str(tmpdir / f"{PREFIX}.csv")),
            *("-segment_list_type", "csv"),
            str(tmpdir / f"{PREFIX}-%d.mp3"),
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await process.communicate()
        if process.returncode != 0:
            raise RuntimeError(f"ffmpeg feilet: {stderr.decode(errors='replace')}")

        with open(tmpdir / f"{PREFIX}.csv", newline="") as listfile:
            chunks = [
                (name, float(end) - float(start))
                for name, start, end in csv.reader(listfile)
            ]
        if not chunks:
            raise RuntimeError("ffmpeg lagde ingen biter")

        for old in outdir.glob(f"{PREFIX}-*.mp3"):
            old.unlink()
        for name, _ in chunks:
            shutil.move(tmpdir / name, outdir / name)
            (outdir / name).chmod(0o644)
    return chunks


async def main(pers) -> None:
    baseurl = os.getenv("NYHETER_BASEURL", "").rstrip("/")
    if not baseurl:
        logger.error("NYHETER_BASEURL er ikke satt, tar ikke opp nyheter")
        return
    outdir = Path(os.getenv("NYHETER_OUTDIR", "/var/www/html"))
    chunks = await record_chunks(os.getenv("NYHETER_STREAM", STREAM_URL), outdir)
    payload = {
        "date": datetime.date.today().isoformat(),
        "chunks": [
            {"url": f"{baseurl}/{name}", "seconds": round(seconds, 1)}
            for name, seconds in chunks
        ],
    }
    await pers.openhab.set_item(ITEM, json.dumps(payload))
    logger.info(f"Tok opp {len(chunks)} nyhetsbiter til {outdir}")
