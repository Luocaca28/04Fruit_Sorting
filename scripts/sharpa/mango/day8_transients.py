"""Summarize placement peak neighborhoods and high-band force variation."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from day7_analysis import COLORS, DIGITS, LABELS, load, rows, save_csv, save_json


def band_rms(x, dt, low=20., high=125.):
    """Hann-weighted, linearly detrended, one-sided force RMS in a fixed band."""
    x = np.asarray(x)
    u = np.linspace(-1.,1.,len(x))
    centered = x-x.mean()
    detrended = centered-u*(u@centered)/(u@u)
    window = np.hanning(len(x))
    coeff = np.fft.rfft(window*detrended)
    hz = np.fft.rfftfreq(len(x),dt)
    keep = (hz>=low)&(hz<=high)
    return float(np.sqrt(2*np.square(abs(coeff[keep])).sum()/(len(x)*(window@window))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--day8",type=Path,required=True)
    args=p.parse_args()
    risk=args.day8/"risk"
    freeze=load(args.day8/"day7_freeze.json")
    result=load(risk/"risk_results.json")
    report_threshold=result["config"]["report_event_threshold_n"]
    trials=[(name,Path(entry["folder"]),entry) for name,entry in freeze["runs"].items() if
            entry["condition"]["kind"] in ("xy","yaw","vision")]
    conditions=list(dict.fromkeys(entry["condition"]["id"] for _,_,entry in trials))
    fig,axes=plt.subplots(len(conditions),2,figsize=(10.6,12.0),layout="constrained")
    records,high_band=[],[]
    for name,folder,entry in trials:
        track=next(folder.glob("track_*/"))
        strategy=entry["strategy"]
        condition=entry["condition"]["id"]
        identifier=dict(run_id=name,strategy=strategy,condition=condition)
        contact_time=float(next(e["time_s"] for e in rows(track/"events.csv") if e["event"]=="table_contact"))
        with np.load(risk/f"{name}.npz",allow_pickle=False) as data:
            force,filtered,phase=data["forces_n"],data["filtered_n"],data["phase"]
            t=data["time_s"]
            dt=float(t[1]-t[0])
            w=(t>=contact_time-.32)&(t<=contact_time+.62)
            for stage in ("HOLD","TRANSPORT","PLACE"):
                mask=phase==stage
                for j,digit in enumerate(DIGITS):
                    high_band.append(dict(**identifier, phase=stage, digit=digit,
                        raw_20_125hz_rms_n=band_rms(force[mask,j],dt),
                        filtered_20_125hz_rms_n=band_rms(filtered[mask,j],dt)))
            for digit in ("thumb","middle"):
                j=DIGITS.index(digit)
                idx=np.flatnonzero(phase=="PLACE")
                k=idx[np.argmax(force[idx,j])]
                records.append(dict(**identifier,digit=digit,place_peak_s=float(t[k]),
                     table_first_contact_event_s=contact_time, peak_minus_table_event_s=float(t[k]-contact_time),
                     raw_peak_n=float(force[k,j]), filtered_at_peak_n=float(filtered[k,j]),
                     raw_minus_filter_n=float(force[k,j]-filtered[k,j]),
                     raw_20_125hz_near_touchdown_rms_n=band_rms(force[w,j],dt),
                     filtered_20_125hz_near_touchdown_rms_n=band_rms(filtered[w,j],dt)))
            a,b=axes[conditions.index(condition)]
            elapsed=t[w]-contact_time
            a.plot(elapsed,force[w,0],c=COLORS[strategy],lw=1,label=LABELS[strategy])
            a.plot(elapsed,filtered[w,0],c=COLORS[strategy],lw=.9,ls="--")
            b.plot(elapsed,data["table_n"][w],c=COLORS[strategy],lw=1)
            a.set_ylabel(condition+"\nThumb normal (N)")
            b.set_ylabel("Table reaction (N)")
    for a,b in axes:
        a.axhline(report_threshold,c="#898989",ls=":",lw=.7)
        for ax in (a,b):
            ax.axvline(0,c="#777777",ls=":",lw=.7)
    axes[0,0].set_title("Thumb raw and 30 ms filtered (dashed)")
    axes[0,1].set_title("Table support")
    axes[0,0].legend(fontsize=8,loc="lower left")
    for ax in axes[-1]:
        ax.set_xlabel("Time relative to first measured table support (s)")
    fig.savefig(risk/"placement_peak_detail.png",dpi=175)
    plt.close(fig)
    save_csv(risk/"placement_peak_detail.csv",records)
    save_csv(risk/"force_band_rms.csv",high_band)
    save_json(risk/"transients.json",dict(placement_peaks=records,stage_force_band=high_band,
        methodology="20–125 Hz one-sided Hann-windowed RMS after linear detrending, no causal attribution"))


if __name__=="__main__":
    main()
