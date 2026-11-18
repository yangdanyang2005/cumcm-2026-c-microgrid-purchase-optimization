"""复现各问预测器，评价日均偏离与单次预测偏离。"""
from __future__ import annotations

import numpy as np

from eval_lib import DATE_END, DATE_FEB1, daterange, error_pack

import importlib

_p2 = importlib.import_module("2")
_p3 = importlib.import_module("3")
_p4 = importlib.import_module("4")


def _hist_pairs(att2) -> tuple[np.ndarray, np.ndarray, list]:
    dates = att2["dates"]
    load, pv = att2["load"], att2["pv"]
    rest = np.array([1.0 if _p2.is_rest_day(d) else 0.0 for d in dates])
    doy = np.array([d.timetuple().tm_yday for d in dates], dtype=float)
    fou = _p2.fourier_terms(doy, 2)
    night = _p2.night_slots(pv[:31])
    days = list(daterange(DATE_FEB1, DATE_END))
    idx = {d: i for i, d in enumerate(dates)}
    mu_l, mu_p, real_l, real_p = [], [], [], []
    for d in days:
        i = idx[d]
        if d.day == 1:
            night = _p2.night_slots(pv[:i]) if i >= 14 else night
        if i < 14:
            hl = load[: max(i, 1)].mean(axis=0)
            hp = pv[: max(i, 1)].mean(axis=0)
        else:
            hl, _, _ = _p2.predict_day_distribution(load, rest, fou, doy, i, _p2.LOAD_TYPE_GAMMA)
            hp, _, _ = _p2.predict_day_distribution(pv, rest, fou, doy, i, _p2.PV_TYPE_GAMMA, night_mask=night)
        mu_l.append(hl)
        mu_p.append(hp)
        real_l.append(load[i])
        real_p.append(pv[i])
    return (
        np.vstack(mu_l),
        np.vstack(mu_p),
        np.vstack(real_l),
        np.vstack(real_p),
        days,
        rest,
        doy,
        fou,
        idx,
    )


def eval_problem2_forecast(data) -> dict:
    print("正在复现问题2历史预测")
    mu_l, mu_p, real_l, real_p, days, *_ = _hist_pairs(data["att2"])
    return {
        "load": error_pack(mu_l, real_l, power=True),
        "pv": error_pack(mu_p, real_p, power=True),
        "note": "0:00 对未来 144 个 10 分钟点的条件均值预测；日均偏离量为日电量绝对误差，每次预测偏离量为时段功率 MAE。",
        "n_days": len(days),
    }


def eval_problem3_forecast(data) -> dict:
    print("正在复现问题3历史预测与附件3预报")
    att2, att3 = data["att2"], data["att3"]
    mu_l, mu_p, real_l, real_p, days, rest, doy, fou, idx = _hist_pairs(att2)
    load, pv = att2["load"], att2["pv"]
    fc_all = _p3.interpolate_all(att3["forecast"], att2["dates"])
    night0 = _p2.night_slots(pv[:31])
    issue_err = {h: [] for h in _p3.ISSUE}
    fused, official0 = [], []
    dma = _p3.DMAWeight()
    for d in days:
        i = idx[d]
        night = _p2.night_slots(pv[:i]) if (d.day == 1 and i >= 14) else night0
        day_mask = ~night
        lo = max(0, i - 45)
        fc0 = fc_all[i, 0]
        fc_cor, _ = _p3.mos_fit_apply(fc0, fc_all[lo:i, 0], pv[lo:i], day_mask)
        w = dma.w
        pv0 = _p3.fuse(fc_cor, mu_p[days.index(d)], w, day_mask)
        fused.append(pv0)
        official0.append(np.where(np.isfinite(fc0), fc0, 0.0))
        for k, h in enumerate(_p3.ISSUE):
            fc = fc_all[i, k]
            m = day_mask & np.isfinite(fc)
            if m.any():
                issue_err[h].append(float(np.mean(np.abs(fc[m] - pv[i, m]))))
        dma.update(_p3.daytime_mae(fc_cor, pv[i], day_mask), _p3.daytime_mae(mu_p[days.index(d)], pv[i], day_mask))
    fused = np.vstack(fused)
    official0 = np.vstack(official0)
    return {
        "load_hist": error_pack(mu_l, real_l, power=True),
        "pv_hist": error_pack(mu_p, real_p, power=True),
        "pv_official_0am": error_pack(official0, real_p, power=True),
        "pv_fused_0am": error_pack(fused, real_p, power=True),
        "official_issue_slot_mae": {str(h): float(np.mean(v)) if v else None for h, v in issue_err.items()},
        "note": "历史条件均值与附件3整点预报经 MOS 校正后，再按 DMA 权重融合。",
        "n_days": len(days),
    }


def eval_problem4_forecast(data) -> dict:
    print("正在复现问题4负载、光伏、电价预测")
    att2, att4 = data["att2"], data["att4"]
    if att4.get("price") is None:
        return {"applicable": False, "note": "未能读取附件4，跳过电价预测评价。"}
    dates = att2["dates"]
    load, pv, prices = att2["load"], att2["pv"], att4["price"]
    rest = np.array([1.0 if _p2.is_rest_day(d) else 0.0 for d in dates])
    doy = np.array([d.timetuple().tm_yday for d in dates], dtype=float)
    fou = _p2.fourier_terms(doy, 2)
    night = _p2.night_slots(pv[:31])
    days = list(daterange(DATE_FEB1, DATE_END))
    idx = {d: i for i, d in enumerate(dates)}
    mu_l, mu_p, mu_pi = [], [], []
    real_l, real_p, real_pi = [], [], []
    for d in days:
        i = idx[d]
        hl, *_ = _p4.predict_curve(load, rest, fou, doy, i, _p2.LOAD_TYPE_GAMMA)
        hp, *_ = _p4.predict_curve(pv, rest, fou, doy, i, _p2.PV_TYPE_GAMMA, night)
        hpi, *_ = _p4.predict_curve(prices, rest, fou, doy, i, _p2.LOAD_TYPE_GAMMA, ymin=_p4.PI_MIN)
        mu_l.append(hl)
        mu_p.append(hp)
        mu_pi.append(hpi)
        real_l.append(load[i])
        real_p.append(pv[i])
        real_pi.append(prices[i])
    return {
        "load": error_pack(np.vstack(mu_l), np.vstack(real_l), power=True),
        "pv": error_pack(np.vstack(mu_p), np.vstack(real_p), power=True),
        "price": error_pack(np.vstack(mu_pi), np.vstack(real_pi), power=False),
        "note": "问题4在 0:00 同时预测负载、光伏和附件4电价；电价误差单位为元/千瓦时。",
        "n_days": len(days),
    }
