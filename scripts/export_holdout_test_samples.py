"""Reconstructs the exact Kaggle GPU test split (seed=42) and exports 100 stratified unseen real Olist holdout orders."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42
OLIST_DIR = Path("data/raw")
OUT_FILE = Path("data/metadata/sample_holdout_orders.csv")
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

INQUIRY_TEMPLATES = {
    "defective_damaged": "Order {oid} arrived damaged and does not work properly. Requesting refund.",
    "wrong_item_sent": "I received the wrong item model for order {oid}. Original packaging intact, requesting return.",
    "late_delivery": "Order {oid} arrived {delay} days late after the estimated delivery date. Requesting refund.",
    "changed_mind": "I changed my mind about order {oid} and no longer need it. Requesting a return.",
    "wardrobing_suspected": "Returning item from order {oid} after wearing it for a weekend event; tags came off.",
    "item_not_received_claim": "Tracking shows delivered for {oid} but package was never received at my doorstep. Refund immediately!",
}


def build_exact_holdout_sample() -> None:
    orders = pd.read_csv(OLIST_DIR / "olist_orders_dataset.csv")
    items = pd.read_csv(OLIST_DIR / "olist_order_items_dataset.csv")
    payments = pd.read_csv(OLIST_DIR / "olist_order_payments_dataset.csv")
    reviews = pd.read_csv(OLIST_DIR / "olist_order_reviews_dataset.csv")
    products = pd.read_csv(OLIST_DIR / "olist_products_dataset.csv")
    customers = pd.read_csv(OLIST_DIR / "olist_customers_dataset.csv")
    cat_trans = pd.read_csv(OLIST_DIR / "product_category_name_translation.csv")

    orders = orders[orders["order_status"] == "delivered"].dropna(
        subset=["order_delivered_customer_date", "order_estimated_delivery_date"]
    ).copy()

    deliv_dt = pd.to_datetime(orders["order_delivered_customer_date"], errors="coerce")
    est_dt = pd.to_datetime(orders["order_estimated_delivery_date"], errors="coerce")
    orders["delivery_delay_days"] = (deliv_dt - est_dt).dt.days.clip(lower=0).fillna(0).astype(int)

    orders = orders.merge(customers[["customer_id", "customer_unique_id"]], on="customer_id", how="left")
    orders["olist_real_orders"] = (
        orders.groupby("customer_unique_id")["order_id"].transform("count").fillna(1).astype(int)
    )

    items_agg = (
        items.sort_values("order_item_id")
        .groupby("order_id", as_index=False)
        .agg({"product_id": "first", "price": "sum", "freight_value": "sum"})
    )
    items_agg = items_agg.merge(
        products[["product_id", "product_category_name"]].drop_duplicates("product_id"),
        on="product_id",
        how="left",
    ).merge(cat_trans, on="product_category_name", how="left")
    items_agg["product_category"] = items_agg["product_category_name_english"].fillna("electronics")

    payments_agg = (
        payments.sort_values("payment_sequential")
        .groupby("order_id", as_index=False)
        .agg({"payment_type": "first", "payment_value": "sum"})
    )

    reviews_dedup = reviews.drop_duplicates(subset=["order_id"], keep="first").copy()
    reviews_dedup["review_score"] = reviews_dedup["review_score"].fillna(3).astype(int)

    base = (
        orders[["order_id", "customer_id", "delivery_delay_days", "olist_real_orders"]]
        .merge(items_agg[["order_id", "product_category", "price", "freight_value"]], on="order_id", how="inner")
        .merge(payments_agg[["order_id", "payment_type", "payment_value"]], on="order_id", how="inner")
        .merge(reviews_dedup[["order_id", "review_score"]], on="order_id", how="inner")
    ).rename(columns={"price": "item_price"})
    base = base[base["item_price"] > 0].reset_index(drop=True)

    # Exact identical RNG sequence as Kaggle GPU notebook (Cell 4) for 100% zero-leakage test split reconstruction
    rng = np.random.default_rng(RANDOM_SEED)
    n = len(base)
    price_arr = base["item_price"].to_numpy(dtype=float)
    delay_arr = base["delivery_delay_days"].to_numpy(dtype=float)
    review_arr = base["review_score"].to_numpy(dtype=float)
    is_voucher = (base["payment_type"] == "voucher").to_numpy(dtype=float)
    high_risk_cats = {"electronics", "watches_gifts", "computers_accessories", "telephony", "fashion_bags_accessories"}
    is_target_cat = base["product_category"].isin(high_risk_cats).to_numpy(dtype=float)

    latent_tier = rng.choice([0, 1, 2], size=n, p=[0.64, 0.21, 0.15])
    account_age = np.where(
        latent_tier == 0,
        rng.gamma(shape=3.0, scale=180.0, size=n),
        np.where(latent_tier == 1, rng.gamma(shape=2.0, scale=130.0, size=n), rng.gamma(shape=1.3, scale=65.0, size=n)),
    ).clip(3, 1800).astype(int)
    total_orders = np.maximum(
        base["olist_real_orders"].to_numpy(dtype=int),
        np.where(
            latent_tier == 0,
            rng.integers(3, 32, size=n),
            np.where(latent_tier == 1, rng.integers(2, 16, size=n), rng.integers(1, 10, size=n)),
        ),
    )
    ret_ratio_raw = np.where(
        latent_tier == 0,
        rng.beta(1.5, 9.0, size=n),
        np.where(latent_tier == 1, rng.beta(3.5, 4.0, size=n), rng.beta(5.0, 2.5, size=n)),
    )
    hist_returns = np.clip(np.round(total_orders * ret_ratio_raw).astype(int), 0, total_orders)
    velocity_30d = np.where(
        latent_tier == 0,
        rng.poisson(0.55, size=n),
        np.where(latent_tier == 1, rng.poisson(2.4, size=n), rng.poisson(4.1, size=n)),
    ).clip(0, 12)
    prior_disputes = np.where(
        latent_tier == 0,
        rng.poisson(0.12, size=n),
        np.where(latent_tier == 1, rng.poisson(0.95, size=n), rng.poisson(2.2, size=n)),
    ).clip(0, 8)
    days_since_deliv = np.where(
        latent_tier == 0,
        rng.integers(1, 30, size=n),
        np.where(latent_tier == 1, rng.integers(12, 52, size=n), rng.integers(1, 45, size=n)),
    )
    has_tags = np.where(
        latent_tier == 0,
        (rng.random(n) < 0.90).astype(int),
        np.where(latent_tier == 1, (rng.random(n) < 0.42).astype(int), (rng.random(n) < 0.30).astype(int)),
    )
    receipt_ok = np.where(
        latent_tier == 0,
        (rng.random(n) < 0.95).astype(int),
        np.where(latent_tier == 1, (rng.random(n) < 0.72).astype(int), (rng.random(n) < 0.48).astype(int)),
    )
    img_match = np.where(
        latent_tier == 0,
        rng.normal(0.86, 0.09, size=n),
        np.where(latent_tier == 1, rng.normal(0.68, 0.14, size=n), rng.normal(0.46, 0.16, size=n)),
    ).clip(0.05, 0.99).round(3)
    ai_img_prob = np.where(
        latent_tier == 0,
        rng.beta(1.5, 11.0, size=n),
        np.where(latent_tier == 1, rng.beta(2.5, 5.5, size=n), rng.beta(5.0, 2.8, size=n)),
    ).clip(0.01, 0.99).round(3)

    reasons_pool = [
        "defective_damaged",
        "wrong_item_sent",
        "late_delivery",
        "changed_mind",
        "wardrobing_suspected",
        "item_not_received_claim",
    ]
    return_reasons = np.empty(n, dtype=object)
    for tier, probs in [
        (0, [0.38, 0.22, 0.16, 0.22, 0.01, 0.01]),
        (1, [0.16, 0.10, 0.10, 0.26, 0.30, 0.08]),
        (2, [0.24, 0.08, 0.05, 0.08, 0.15, 0.40]),
    ]:
        mask = latent_tier == tier
        return_reasons[mask] = rng.choice(reasons_pool, size=mask.sum(), p=probs)

    ret_ratio_actual = hist_returns / np.maximum(total_orders, 1)
    log_price = np.log1p(price_arr)
    non_linear_logit = (
        -2.65
        + 3.60 * ret_ratio_actual
        + 0.45 * velocity_30d
        + 0.72 * prior_disputes
        + 2.40 * (ai_img_prob ** 1.5)
        - 1.85 * img_match
        - 0.0022 * account_age
        + 0.28 * log_price * (ret_ratio_actual > 0.35)
        + 0.65 * (1 - has_tags) * (days_since_deliv > 14)
        + 0.55 * (1 - receipt_ok)
        + 0.38 * is_voucher
        + 0.25 * is_target_cat * (price_arr > 120.0)
        - 0.32 * (delay_arr > 3)
        + 0.20 * (review_arr <= 2) * (delay_arr == 0)
        + 0.90 * (return_reasons == "item_not_received_claim")
        + 0.65 * (return_reasons == "wardrobing_suspected")
        + rng.normal(0.0, 0.55, size=n)
    )
    true_abuse_prob = 1.0 / (1.0 + np.exp(-non_linear_logit))
    is_fraud_or_abuse = (rng.random(n) < true_abuse_prob).astype(int)

    behavior_label = np.where(
        is_fraud_or_abuse == 0,
        "Legitimate Return",
        np.where(
            (true_abuse_prob >= 0.78) | (ai_img_prob >= 0.55) | (return_reasons == "item_not_received_claim"),
            "Fraudulent Return",
            "Policy Abuser",
        ),
    )

    df = base.copy()
    df["customer_account_age_days"] = account_age
    df["total_orders_count"] = total_orders
    df["historical_returns_count"] = hist_returns
    df["return_velocity_30d"] = velocity_30d
    df["prior_disputes_count"] = prior_disputes
    df["days_since_delivery"] = days_since_deliv
    df["has_original_tags"] = has_tags
    df["receipt_provided"] = receipt_ok
    df["image_match_score"] = img_match
    df["ai_generated_image_prob"] = ai_img_prob
    df["return_reason"] = return_reasons
    df["behavior_label"] = behavior_label
    df["is_fraud_or_abuse"] = is_fraud_or_abuse

    # Exact identical split -> 14,374 unseen holdout test rows
    _, temp_df = train_test_split(df, test_size=0.30, stratify=df["behavior_label"], random_state=RANDOM_SEED)
    _, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["behavior_label"], random_state=RANDOM_SEED)
    print(f"Reconstructed exact unseen holdout test split: {len(test_df):,} rows (expected 14,374)")
    assert len(test_df) == 14374

    # Stratify 100 diverse unseen holdout orders across all 5 operational scenarios
    restricted_cats = {"health_beauty", "underwear_beachwear", "food_drink", "diapers_and_hygiene"}
    used_ids = set()

    def take_slice(mask: pd.Series, k: int, tag: str) -> pd.DataFrame:
        cand = test_df[mask & (~test_df["order_id"].isin(used_ids))]
        picked = cand.sample(n=min(k, len(cand)), random_state=RANDOM_SEED).copy()
        picked["scenario_group"] = tag
        used_ids.update(picked["order_id"].tolist())
        return picked

    s1 = take_slice(
        (test_df["is_fraud_or_abuse"] == 0)
        & (test_df["item_price"] < 50.0)
        & (test_df["days_since_delivery"] <= 28)
        & (test_df["has_original_tags"] == 1)
        & (~test_df["product_category"].isin(restricted_cats)),
        20,
        "Low-Value Legitimate (<$50)",
    )
    s2 = take_slice(
        (test_df["is_fraud_or_abuse"] == 0)
        & (test_df["item_price"] >= 50.0)
        & (test_df["has_original_tags"] == 1)
        & (~test_df["product_category"].isin(restricted_cats)),
        20,
        "High-Value Legitimate (>=$50 Cap)",
    )
    s3 = take_slice(
        test_df["product_category"].isin(restricted_cats),
        15,
        "Hygiene-Restricted Category",
    )
    s4 = take_slice(
        test_df["delivery_delay_days"] > 3,
        15,
        "Late Courier Delivery (>3d Delay)",
    )
    s5 = take_slice(
        test_df["is_fraud_or_abuse"] == 1,
        30,
        "High-Risk Fraud / Policy Abuse",
    )

    sample_df = pd.concat([s1, s2, s3, s4, s5], ignore_index=True)
    sample_df["customer_inquiry_text"] = sample_df.apply(
        lambda r: INQUIRY_TEMPLATES.get(
            str(r["return_reason"]), INQUIRY_TEMPLATES["defective_damaged"]
        ).format(oid=r["order_id"], delay=max(1, int(r["delivery_delay_days"]))),
        axis=1,
    )

    cols = [
        "order_id",
        "customer_id",
        "scenario_group",
        "product_category",
        "item_price",
        "freight_value",
        "payment_type",
        "days_since_delivery",
        "delivery_delay_days",
        "customer_account_age_days",
        "total_orders_count",
        "historical_returns_count",
        "return_velocity_30d",
        "prior_disputes_count",
        "review_score",
        "has_original_tags",
        "receipt_provided",
        "image_match_score",
        "ai_generated_image_prob",
        "return_reason",
        "customer_inquiry_text",
        "behavior_label",
        "is_fraud_or_abuse",
    ]
    sample_df[cols].to_csv(OUT_FILE, index=False)
    print(f"Exported {len(sample_df)} zero-leakage unseen real Olist holdout orders -> {OUT_FILE} ({OUT_FILE.stat().st_size/1024:.1f} KiB)")
    print(sample_df["scenario_group"].value_counts().to_string())


if __name__ == "__main__":
    build_exact_holdout_sample()
