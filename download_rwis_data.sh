#!/usr/bin/env bash
#
# Downloads IA_RWIS data from the Iowa Environmental Mesonet for a date range.
#
# The download is split into one request per calendar year so the output is
# rwis_data_YYYY.txt, matching the per-year files used by wrangle_data.py.
# Each request is clipped to the requested [START, END] window.
#
# Usage:
#   ./download_rwis_data.sh <output_dir> <start_date> <end_date> [sleep_seconds]
#
# Examples:
#   ./download_rwis_data.sh dataset 2026-01-01 2026-12-01
#   ./download_rwis_data.sh dataset 2015-01-01 2025-12-31 300
#
# Dates are YYYY-MM-DD in UTC. END should be the last complete UTC day.

set -euo pipefail

OUTDIR="${1:-dataset}"
START="${2:-2026-01-01}"
END="${3:-$(date -u +%Y-%m-%d)}"
SLEEP_SECONDS="${4:-60}"

mkdir -p "$OUTDIR"

BASE_URL="https://mesonet.agron.iastate.edu/cgi-bin/request/rwis.py"

START_YEAR="${START%%-*}"
END_YEAR="${END%%-*}"

echo "Downloading IA_RWIS ${START} .. ${END} into ${OUTDIR}/"

for (( year=START_YEAR; year<=END_YEAR; year++ )); do
    outfile="${OUTDIR}/rwis_data_${year}.txt"

    # Clip the request window to the requested range.
    req_start="${START}"
    req_end="${END}"
    if (( year > START_YEAR )); then
        req_start="${year}-01-01"
    fi
    if (( year < END_YEAR )); then
        req_end="${year}-12-31"
    fi

    sy="${req_start%%-*}"; rest="${req_start#*-}"; sm="${rest%%-*}"; sd="${rest##*-}"
    ey="${req_end%%-*}";   rest="${req_end#*-}";   em="${rest%%-*}";   ed="${rest##*-}"

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ${year}: ${req_start} .. ${req_end} -> ${outfile}"

    curl -sS "${BASE_URL}" \
        --data-urlencode "network=IA_RWIS" \
        --data-urlencode "stations=_ALL" \
        --data-urlencode "year1=${sy}" \
        --data-urlencode "month1=${sm}" \
        --data-urlencode "day1=${sd}" \
        --data-urlencode "hour1=0" \
        --data-urlencode "minute1=0" \
        --data-urlencode "year2=${ey}" \
        --data-urlencode "month2=${em}" \
        --data-urlencode "day2=${ed}" \
        --data-urlencode "hour2=23" \
        --data-urlencode "minute2=0" \
        --data-urlencode "tz=Etc/UTC" \
        --data-urlencode "what=txt" \
        --data-urlencode "delim=comma" \
        --data-urlencode "gis=yes" \
        -G -o "${outfile}"

    if [[ -s "${outfile}" ]]; then
        echo "  -> OK ($(wc -l < "${outfile}") lines)"
    else
        echo "  -> WARNING: ${outfile} is empty!"
    fi

    if (( year < END_YEAR )); then
        echo "  Sleeping ${SLEEP_SECONDS}s before next request..."
        sleep "${SLEEP_SECONDS}"
    fi
done

echo "Done. Files written to ${OUTDIR}"
