"""The 2021 temperature-ramp phase and ambient temperature of each recording.

Computed the way the 2021 analysis builds ``ramp_phase`` and ``ambient_temp_c`` in
``analysis/outputs/data/colony_video.csv.gz``, from its ``ramp_metadata.csv`` (each colony's ramp
boundaries) and ``temperature_minutes.csv.gz`` (screened probe readings per minute). On 2026-12-02 this
matched the analysis's phase and temperature for all 30,571 of its videos. Unlike that table, it covers
every recording, including ones without tracking data.

The four phases compared beside a composite split cooling (ramp start to coldest) and recovery (coldest
to the return to 27 °C, the analysis's ``return_to_baseline``) by ambient temperature: upper 18–28 °C,
lower 8–18 °C, each including its lower bound.
"""

from __future__ import annotations

import csv
import gzip
import re
from dataclasses import dataclass
from pathlib import Path

from core.nest_maps import COMPOSITE_PARTS

ANALYSIS_DATA = Path('analysis') / 'outputs' / 'data'
RAMP_TABLE = 'ramp_metadata.csv'
TEMPERATURE_TABLE = 'temperature_minutes.csv.gz'
AMBIENT_PROBE = '2'  # probe 2 is ambient, as in the analysis


@dataclass(frozen=True)
class RampPhase:
    key: str
    label: str
    analysis_phase: str  # the analysis's ramp_phase it is part of
    low: float  # °C, included
    high: float  # °C, excluded

    def holds(self, analysis_phase, temperature):
        return (analysis_phase == self.analysis_phase and temperature is not None
                and self.low <= temperature < self.high)


PHASES = (
    RampPhase('upper_cooling', 'Upper cooling', 'cooling', 18.0, 28.0),
    RampPhase('lower_cooling', 'Lower cooling', 'cooling', 8.0, 18.0),
    RampPhase('lower_recovery', 'Lower recovery', 'return_to_baseline', 8.0, 18.0),
    RampPhase('upper_recovery', 'Upper recovery', 'return_to_baseline', 18.0, 28.0),
)
PHASES_BY_KEY = {phase.key: phase for phase in PHASES}
_NAME = re.compile(r'(?:col|colony)[-_]?0*(\d+)[-_](\d{4}-\d{2}-\d{2})[-_](\d{2})-(\d{2})-(\d{2})', re.IGNORECASE)
_COMPOSITE = re.compile(r'(?:col|colony)[-_]?0*(\d+)[-_](\d{4}-\d{2}-\d{2})(?:[-_](?:'
                        + '|'.join(COMPOSITE_PARTS) + r'))?[-_]nest_image$', re.IGNORECASE)


def composite_day(image):
    """(colony, 'YYYY-MM-DD') of a composite named like col_12-2021-06-12-nest_image.png, or None.

    Single frames such as start_of_ramp_images/col_12-2021-06-12_13-00-01.png are not composites.
    """
    match = _COMPOSITE.search(Path(image).stem)
    return (int(match.group(1)), match.group(2)) if match else None


def recording_moment(path):
    """(colony, 'YYYY-MM-DD HH:MM:SS') from a name like col_12-2021-06-12_13-00-01, or None."""
    match = _NAME.search(Path(path).stem)
    if not match:
        return None
    colony, date, hours, minutes, seconds = match.groups()
    return int(colony), f'{date} {hours}:{minutes}:{seconds}'


def find_ramp_data(start):
    """The analysis data folder holding the ramp tables, looking up from `start` (the composites folder)."""
    if start is None:
        return None
    start = Path(start)
    for folder in [start, *list(start.parents)[:3]]:
        candidate = folder / ANALYSIS_DATA
        if (candidate / RAMP_TABLE).is_file() and (candidate / TEMPERATURE_TABLE).is_file():
            return candidate
    return None


@dataclass(frozen=True)
class RecordingPhase:
    analysis_phase: str | None  # None off the ramp day
    temperature: float | None  # ambient °C, None when unknown
    phase: RampPhase | None  # one of PHASES, or None


class RampData:
    """Ramp boundaries and ambient temperatures of the 2021 colonies, read from the analysis tables."""

    def __init__(self, folder):
        self.folder = Path(folder)
        with open(self.folder / RAMP_TABLE, newline='', encoding='utf-8') as handle:
            self.ramps = {int(row['colony_id']): row for row in csv.DictReader(handle)}
        self._ambient = None  # read on first use: the minute table takes most of a second

    @property
    def ambient(self):
        """(colony, 'YYYY-MM-DD HH:MM') -> ambient °C or None, on ramp days only."""
        if self._ambient is None:
            days = {colony: row['recording_date'] for colony, row in self.ramps.items()}
            ambient = {}
            with gzip.open(self.folder / TEMPERATURE_TABLE, 'rt', newline='', encoding='utf-8') as handle:
                for row in csv.DictReader(handle):
                    if row['probe'] != AMBIENT_PROBE:
                        continue
                    colony = int(row['colony_id'])
                    if days.get(colony) != row['minute'][:10]:
                        continue
                    value = row['clean_c']
                    ambient[(colony, row['minute'])] = None if value in ('', 'NA') else float(value)
            self._ambient = ambient
        return self._ambient

    def ramp_day(self, colony):
        ramp = self.ramps.get(colony)
        return ramp['recording_date'] if ramp else None

    def is_ramp_day(self, image):
        """Whether an image is the composite of its colony's ramp day."""
        day = composite_day(image)
        return day is not None and self.ramp_day(day[0]) == day[1]

    def recovery_split(self, colony):
        """Whether recovery is separated from heating (not for the four colonies with a flagged probe)."""
        ramp = self.ramps.get(colony)
        return bool(ramp) and ramp['baseline_split_status'] == 'observed_27c_return'

    def analysis_phase(self, colony, moment):
        """The analysis's ramp_phase for a 'YYYY-MM-DD HH:MM:SS' moment of the colony's ramp day."""
        ramp = self.ramps[colony]
        if moment < ramp['ramp_start']:
            return 'before_ramp'
        if moment < ramp['ramp_coldest']:
            return 'cooling'
        if self.recovery_split(colony):
            if moment < ramp['return_to_baseline_at']:
                return 'return_to_baseline'
            if moment <= ramp['ramp_hottest']:
                return 'heating'
        elif moment <= ramp['ramp_hottest']:
            return 'warming_unsplit'
        if moment <= ramp['ramp_stop']:
            return 'post_peak'
        return 'after_ramp'

    def phase_of(self, path):
        """The ramp phase of a recording, from its name. Off the ramp day everything is None."""
        moment = recording_moment(path)
        if moment is None or self.ramp_day(moment[0]) != moment[1][:10]:
            return RecordingPhase(None, None, None)
        colony, when = moment
        analysis_phase = self.analysis_phase(colony, when)
        temperature = self.ambient.get((colony, when[:16]))
        phase = next((p for p in PHASES if p.holds(analysis_phase, temperature)), None)
        return RecordingPhase(analysis_phase, temperature, phase)
