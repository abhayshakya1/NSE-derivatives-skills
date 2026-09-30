"""Scheduled macro events that move Indian index options (2016-2024 research window + a few later for reference).
RBI dates spot-verified against RBI/news for 2016-10, 2018-06, the 2019-20 cycle, 2023-12 and 2024-02; others from the
RBI policy archive as recalled. FOMC = US decision day; its Indian impact session is the NEXT NSE session."""
import pandas as pd

RBI = """2016-02-02 2016-04-05 2016-06-07 2016-08-09 2016-10-04 2016-12-07
2017-02-08 2017-04-06 2017-06-07 2017-08-02 2017-10-04 2017-12-06
2018-02-07 2018-04-05 2018-06-06 2018-08-01 2018-10-05 2018-12-05
2019-02-07 2019-04-04 2019-06-06 2019-08-07 2019-10-04 2019-12-05
2020-02-06 2020-03-27 2020-05-22 2020-08-06 2020-10-09 2020-12-04
2021-02-05 2021-04-07 2021-06-04 2021-08-06 2021-10-08 2021-12-08
2022-02-10 2022-04-08 2022-05-04 2022-06-08 2022-08-05 2022-09-30 2022-12-07
2023-02-08 2023-04-06 2023-06-08 2023-08-10 2023-10-06 2023-12-08
2024-02-08 2024-04-05 2024-06-07 2024-08-08 2024-10-09 2024-12-06""".split()
FOMC = """2016-01-27 2016-03-16 2016-04-27 2016-06-15 2016-07-27 2016-09-21 2016-11-02 2016-12-14
2017-02-01 2017-03-15 2017-05-03 2017-06-14 2017-07-26 2017-09-20 2017-11-01 2017-12-13
2018-01-31 2018-03-21 2018-05-02 2018-06-13 2018-08-01 2018-09-26 2018-11-08 2018-12-19
2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11
2020-01-29 2020-03-03 2020-03-15 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16
2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18""".split()
BUDGET = "2016-02-29 2017-02-01 2018-02-01 2019-02-01 2019-07-05 2020-02-01 2021-02-01 2022-02-01 2023-02-01 2024-02-01 2024-07-23".split()
ELECTION = "2019-05-20 2019-05-23 2024-06-03 2024-06-04".split()  # exit-poll Mondays + counting days


def impact_sessions(sessions):
    """Map each event to the NSE session it hits: same day if a session (RBI/Budget/elections), else the next session;
    FOMC always the next session after the US decision date. Returns DataFrame [session, kind, event_date]."""
    ses = pd.DatetimeIndex(sessions)
    rows = []
    for kind, dates, nxt in (("RBI", RBI, False), ("FOMC", FOMC, True), ("BUDGET", BUDGET, False), ("ELECTION", ELECTION, False)):
        for d in pd.to_datetime(dates):
            i = ses.searchsorted(d, side="right" if nxt else "left")
            if i < len(ses):
                rows.append({"session": ses[i], "kind": kind, "event_date": d})
    return pd.DataFrame(rows)
