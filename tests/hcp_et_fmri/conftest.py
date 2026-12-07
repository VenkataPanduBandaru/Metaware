"""Builders for synthetic EyeLink ``.asc`` files and HCP summary csv files."""
import pytest


def build_asc_text(n_trs=5, trialid_for_every_tr=True, binocular=False, hz=100):
    """Return the text of a small EyeLink ASCII recording.

    The recording starts at t=1000 ms and covers ``n_trs`` TRs of 1000 ms. With
    ``trialid_for_every_tr`` there is a ``TRIALID k`` message at each TR onset, otherwise only
    ``TRIALID 1`` (the format of the HCP subjects that failed to align). Events: one fixation
    per TR, one saccade whose coordinates are lost (``.``), one blink.
    """
    step = 1000 // hz
    lines = ["** CONVERTED using edf2asc (synthetic test file)",
             "MSG\t500 DISPLAY_COORDS 0 0 1024 768",
             "INPUT\t600\t127",
             "START\t1000 \tLEFT\tSAMPLES\tEVENTS"]
    ks = range(1, n_trs + 1) if trialid_for_every_tr else [1]
    for k in ks:
        lines.append(f"MSG\t{1000 + (k - 1) * 1000} TRIALID {k}")
    for t in range(1000, 1000 + n_trs * 1000, step):
        if binocular:
            lines.append(f"{t}\t  500.0\t 300.0\t 1000.0\t 520.0\t 310.0\t 1100.0\t.....")
        else:
            lines.append(f"{t}\t  500.0\t 300.0\t 1000.0\t.....")
    for k in range(n_trs):
        start = 1000 + k * 1000 + 100
        lines.append(f"EFIX L   {start}\t{start + 200}\t200\t  500.0\t  300.0\t  1000")
    lines.append("ESACC L  1300\t1330\t30\t     .\t     .\t  500.0\t  300.0\t   2.17\t    130")
    lines.append("ESACC L  2300\t2330\t30\t  450.0\t  280.0\t  500.0\t  300.0\t   1.50\t     90")
    lines.append("EBLINK L 1500\t1600\t100")
    lines.append("END\t9999 \tSAMPLES\tEVENTS\tRES\t  44.79\t  44.76")
    return "\n".join(lines) + "\n"


@pytest.fixture
def asc_text():
    return build_asc_text


@pytest.fixture
def write_asc(tmp_path):
    def write(name="subj.asc", **kw):
        p = tmp_path / name
        p.write_text(build_asc_text(**kw), encoding="utf-8")
        return p
    return write


@pytest.fixture
def write_summary(tmp_path):
    def write(n_trs=5, tr_count=None, name="summary.csv"):
        tr_count = n_trs if tr_count is None else tr_count
        p = tmp_path / name
        p.write_text(
            "subject,scan,block,failsafe,startline,endline,numlines,srate,durexpected,duration,"
            "durfrac,eyefrac,TRcount,TRonset,TRduration,TRfrac\n"
            f"999999,MOV1,1,0,1,100,100,100,{n_trs},{n_trs + 1},100,100,{tr_count},1.0,{float(n_trs)},100\n",
            encoding="utf-8")
        return p
    return write
