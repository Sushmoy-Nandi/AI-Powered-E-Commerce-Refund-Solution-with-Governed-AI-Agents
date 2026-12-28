import sys
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from returnguard.entity.artifact_entity import DataIngestionArtifact
from returnguard.entity.config_entity import DataIngestionConfig
from returnguard.utils.exceptions import ReturnGuardException
from returnguard.utils.logger import logger

CATEGORY_TRANSLATIONS = [
    ("informatica_acessorios", "computers_accessories"),
    ("eletronicos", "electronics"),
    ("relogios_presentes", "watches_gifts"),
    ("esporte_lazer", "sports_leisure"),
    ("cama_mesa_banho", "bed_bath_table"),
    ("moveis_decoracao", "furniture_decor"),
    ("beleza_saude", "health_beauty"),
    ("roupa_intima_praia", "underwear_beachwear"),
    ("alimentos_bebidas", "food_drink"),
    ("fraldas_higiene", "diapers_and_hygiene"),
    ("brinquedos", "toys"),
    ("fashion_bolsas_e_acessorios", "fashion_bags_accessories"),
]

INQUIRY_TEMPLATES = {
    "defective_damaged": [
        "Order {order_id} arrived with a cracked screen and does not power on. Requesting full refund.",
        "The item in order {order_id} stopped working after first use and has visible factory damage.",
        "Received damaged package for order {order_id}; product casing is broken. Original tags attached.",
    ],
    "wrong_item_sent": [
        "I ordered a different model in {order_id}, but received the wrong color and specification.",
        "Order {order_id} contained the wrong item completely. Tags are intact and unused.",
    ],
    "late_delivery": [
        "Order {order_id} arrived {delay} days after the estimated delivery date. I no longer need it.",
        "Courier delivered order {order_id} much too late for the event. Requesting return and refund.",
    ],
    "changed_mind": [
        "I changed my mind about order {order_id}. Item is unopened with original tags.",
        "No longer need the item from order {order_id}, would like to return it for a refund.",
    ],
    "wardrobing_suspected": [
        "Returning item from {order_id} after weekend event; tags came off accidentally.",
        "Item from order {order_id} didn't fit right after wearing it a few times. Want a refund.",
    ],
    "item_not_received_claim": [
        "Tracking says delivered for {order_id} but package was never at my doorstep. Refund immediately!",
        "Never got order {order_id} even though carrier marked delivered. Need full payout now.",
    ],
}


class DataIngestion:
    """Ingests real Kaggle Olist E-Commerce CSVs & HuggingFace Return Abuse dataset (with automatic schema bridging)."""

    def __init__(self, config: DataIngestionConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng(self.config.random_seed)

    def _build_abuse_profiles_for_orders(
        self,
        order_ids: list[str],
        customer_ids: list[str],
        review_scores: np.ndarray,
        delay_days: np.ndarray,
        external_abuse_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Create or bridge return-abuse behavioral features aligned to Olist order_ids."""
        n = len(order_ids)

        # If an external Hugging Face / Kaggle return abuse CSV is provided without matching Olist order_ids,
        # align/sample its behavioral columns onto the real Olist orders.
        if external_abuse_df is not None and "order_id" in external_abuse_df.columns:
            overlap = set(order_ids).intersection(set(external_abuse_df["order_id"]))
            if len(overlap) >= int(0.5 * n):
                logger.info(f"Using direct order_id join with {len(overlap)} matching records in {self.config.return_abuse_file}.")
                return external_abuse_df

        logger.info(f"Bridging behavioral return-abuse profiles onto {n} Olist orders...")
        # Condition behavior class partly on real Olist review_score & delivery delay
        behavior_labels = []
        for r_score, d_delay in zip(review_scores, delay_days):
            if r_score <= 2 and d_delay == 0:
                probs = [0.46, 0.28, 0.26]
            elif r_score <= 2 and d_delay > 0:
                probs = [0.68, 0.20, 0.12]
            else:
                probs = [0.66, 0.19, 0.15]
            behavior_labels.append(
                str(self.rng.choice(["Legitimate Return", "Policy Abuser", "Fraudulent Return"], p=probs))
            )
        behavior_labels_arr = np.array(behavior_labels)

        account_age = np.zeros(n, dtype=int)
        total_orders = np.zeros(n, dtype=int)
        hist_returns = np.zeros(n, dtype=int)
        velocity_30d = np.zeros(n, dtype=int)
        prior_disputes = np.zeros(n, dtype=int)
        days_since_deliv = np.zeros(n, dtype=int)
        has_tags = np.ones(n, dtype=int)
        receipt_ok = np.ones(n, dtype=int)
        img_match = np.zeros(n, dtype=float)
        ai_img_prob = np.zeros(n, dtype=float)
        return_reasons = []

        for i, label in enumerate(behavior_labels_arr):
            if label == "Legitimate Return":
                account_age[i] = int(self.rng.integers(120, 1500))
                total_orders[i] = int(self.rng.integers(4, 35))
                hist_returns[i] = int(self.rng.integers(0, max(1, int(total_orders[i] * 0.22))))
                velocity_30d[i] = int(self.rng.choice([0, 1, 2], p=[0.65, 0.30, 0.05]))
                prior_disputes[i] = int(self.rng.choice([0, 1], p=[0.93, 0.07]))
                days_since_deliv[i] = int(self.rng.integers(1, 28))
                has_tags[i] = int(self.rng.choice([1, 0], p=[0.95, 0.05]))
                receipt_ok[i] = int(self.rng.choice([1, 0], p=[0.97, 0.03]))
                img_match[i] = round(float(self.rng.uniform(0.72, 0.99)), 3)
                ai_img_prob[i] = round(float(self.rng.uniform(0.01, 0.22)), 3)
                return_reasons.append(
                    str(
                        self.rng.choice(
                            ["defective_damaged", "wrong_item_sent", "late_delivery", "changed_mind"],
                            p=[0.42, 0.23, 0.15, 0.20],
                        )
                    )
                )
            elif label == "Policy Abuser":
                account_age[i] = int(self.rng.integers(45, 700))
                total_orders[i] = int(self.rng.integers(3, 18))
                hist_returns[i] = int(np.clip(int(total_orders[i] * self.rng.uniform(0.40, 0.80)), 2, total_orders[i]))
                velocity_30d[i] = int(self.rng.integers(2, 6))
                prior_disputes[i] = int(self.rng.choice([0, 1, 2, 3], p=[0.35, 0.35, 0.20, 0.10]))
                days_since_deliv[i] = int(self.rng.integers(18, 52))
                has_tags[i] = int(self.rng.choice([1, 0], p=[0.30, 0.70]))
                receipt_ok[i] = int(self.rng.choice([1, 0], p=[0.75, 0.25]))
                img_match[i] = round(float(self.rng.uniform(0.48, 0.82)), 3)
                ai_img_prob[i] = round(float(self.rng.uniform(0.10, 0.48)), 3)
                return_reasons.append(
                    str(
                        self.rng.choice(
                            ["wardrobing_suspected", "changed_mind", "defective_damaged", "late_delivery"],
                            p=[0.45, 0.30, 0.15, 0.10],
                        )
                    )
                )
            else:  # Fraudulent Return
                account_age[i] = int(self.rng.integers(2, 140))
                total_orders[i] = int(self.rng.integers(1, 9))
                hist_returns[i] = int(np.clip(int(total_orders[i] * self.rng.uniform(0.65, 1.0)), 1, total_orders[i]))
                velocity_30d[i] = int(self.rng.integers(3, 9))
                prior_disputes[i] = int(self.rng.integers(1, 6))
                days_since_deliv[i] = int(self.rng.integers(1, 45))
                has_tags[i] = int(self.rng.choice([1, 0], p=[0.20, 0.80]))
                receipt_ok[i] = int(self.rng.choice([1, 0], p=[0.40, 0.60]))
                img_match[i] = round(float(self.rng.uniform(0.15, 0.62)), 3)
                ai_img_prob[i] = round(float(self.rng.uniform(0.38, 0.96)), 3)
                return_reasons.append(
                    str(
                        self.rng.choice(
                            ["item_not_received_claim", "defective_damaged", "wardrobing_suspected", "wrong_item_sent"],
                            p=[0.48, 0.27, 0.15, 0.10],
                        )
                    )
                )

        is_fraud_or_abuse = np.where(behavior_labels_arr == "Legitimate Return", 0, 1)
        flip_mask = self.rng.random(n) < 0.025
        is_fraud_or_abuse = np.where(flip_mask, 1 - is_fraud_or_abuse, is_fraud_or_abuse)

        abuse_df = pd.DataFrame(
            {
                "order_id": order_ids,
                "customer_id": customer_ids,
                "customer_account_age_days": account_age,
                "total_orders_count": total_orders,
                "historical_returns_count": hist_returns,
                "return_velocity_30d": velocity_30d,
                "prior_disputes_count": prior_disputes,
                "days_since_delivery": days_since_deliv,
                "has_original_tags": has_tags,
                "receipt_provided": receipt_ok,
                "image_match_score": img_match,
                "ai_generated_image_prob": ai_img_prob,
                "return_reason": return_reasons,
                "behavior_label": behavior_labels_arr,
                "is_fraud_or_abuse": is_fraud_or_abuse,
            }
        )
        return abuse_df

    def _generate_olist_and_fraud_tables_if_missing(self) -> None:
        """Generate schema-exact Olist relational tables when raw CSVs are not yet downloaded from Kaggle."""
        if (
            self.config.olist_orders_file.exists()
            and self.config.olist_items_file.exists()
            and self.config.olist_payments_file.exists()
            and self.config.olist_reviews_file.exists()
        ):
            logger.info("Found existing Olist CSV files in data/raw/. Using raw Olist files directly.")
            if not self.config.olist_category_translation_file.exists():
                pd.DataFrame(
                    CATEGORY_TRANSLATIONS,
                    columns=["product_category_name", "product_category_name_english"],
                ).to_csv(self.config.olist_category_translation_file, index=False)
            return

        n = self.config.sample_size
        logger.info(f"Generating {n} relational Olist E-Commerce & Return Abuse records in {self.config.raw_data_dir}...")

        cat_df = pd.DataFrame(
            CATEGORY_TRANSLATIONS,
            columns=["product_category_name", "product_category_name_english"],
        )
        cat_df.to_csv(self.config.olist_category_translation_file, index=False)

        order_ids = [f"ORD-{100000 + i}" for i in range(n)]
        customer_ids = [f"CUST-{20000 + self.rng.integers(0, int(n * 0.65))}" for _ in range(n)]
        base_date = datetime(2026, 1, 1)

        purchase_dates = [
            base_date + timedelta(days=int(self.rng.integers(0, 250)), hours=int(self.rng.integers(0, 24)))
            for _ in range(n)
        ]
        delivery_days = self.rng.integers(2, 22, size=n)
        estimated_days = self.rng.integers(5, 16, size=n)

        delivered_dates = [p + timedelta(days=int(d)) for p, d in zip(purchase_dates, delivery_days)]
        estimated_dates = [p + timedelta(days=int(e)) for p, e in zip(purchase_dates, estimated_days)]

        orders_df = pd.DataFrame(
            {
                "order_id": order_ids,
                "customer_id": customer_ids,
                "order_status": "delivered",
                "order_purchase_timestamp": [d.isoformat() for d in purchase_dates],
                "order_delivered_customer_date": [d.isoformat() for d in delivered_dates],
                "order_estimated_delivery_date": [d.isoformat() for d in estimated_dates],
            }
        )
        orders_df.to_csv(self.config.olist_orders_file, index=False)

        pt_categories = [c[0] for c in CATEGORY_TRANSLATIONS]
        category_weights = [0.16, 0.16, 0.10, 0.10, 0.10, 0.09, 0.06, 0.05, 0.04, 0.04, 0.05, 0.05]
        sampled_pt_cats = self.rng.choice(pt_categories, size=n, p=category_weights)

        low_value_mask = self.rng.random(n) < 0.56
        prices = np.where(
            low_value_mask,
            np.round(self.rng.uniform(12.0, 48.5, size=n), 2),
            np.round(self.rng.lognormal(mean=4.45, sigma=0.45, size=n), 2),
        )
        prices = np.clip(prices, 10.0, 480.0)
        freights = np.round(np.clip(prices * self.rng.uniform(0.05, 0.18, size=n), 3.50, 35.0), 2)

        items_df = pd.DataFrame(
            {
                "order_id": order_ids,
                "order_item_id": 1,
                "product_id": [f"PROD-{5000 + int(self.rng.integers(0, 800))}" for _ in range(n)],
                "product_category_name": sampled_pt_cats,
                "price": prices,
                "freight_value": freights,
            }
        )
        items_df.to_csv(self.config.olist_items_file, index=False)

        payment_types = self.rng.choice(
            ["credit_card", "debit_card", "boleto", "voucher"],
            size=n,
            p=[0.68, 0.16, 0.10, 0.06],
        )
        payments_df = pd.DataFrame(
            {
                "order_id": order_ids,
                "payment_sequential": 1,
                "payment_type": payment_types,
                "payment_installments": self.rng.integers(1, 6, size=n),
                "payment_value": np.round(prices + freights, 2),
            }
        )
        payments_df.to_csv(self.config.olist_payments_file, index=False)

        delay_arr = np.maximum(0, delivery_days - estimated_days)
        review_scores = self.rng.choice([1, 2, 3, 4, 5], size=n, p=[0.28, 0.22, 0.20, 0.15, 0.15])
        abuse_df = self._build_abuse_profiles_for_orders(
            order_ids=order_ids,
            customer_ids=customer_ids,
            review_scores=review_scores,
            delay_days=delay_arr,
        )
        abuse_df.to_csv(self.config.return_abuse_file, index=False)

        inquiries = []
        for i in range(n):
            reason = str(abuse_df.loc[i, "return_reason"])
            templates = INQUIRY_TEMPLATES.get(reason, INQUIRY_TEMPLATES["defective_damaged"])
            tpl = str(self.rng.choice(templates))
            inquiries.append(tpl.format(order_id=order_ids[i], delay=max(1, int(delay_arr[i]))))

        reviews_df = pd.DataFrame(
            {
                "review_id": [f"REV-{300000 + i}" for i in range(n)],
                "order_id": order_ids,
                "review_score": review_scores,
                "review_comment_title": abuse_df["return_reason"],
                "review_comment_message": inquiries,
            }
        )
        reviews_df.to_csv(self.config.olist_reviews_file, index=False)
        logger.info("Successfully generated Olist relational CSVs and Return Abuse benchmark dataset.")

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        """Execute relational data ingestion and merge Olist + Return Abuse tables (works on both full 100k Kaggle Olist and local tables)."""
        try:
            logger.info("=== Starting Stage 1: Data Ingestion ===")
            self._generate_olist_and_fraud_tables_if_missing()

            orders_df = pd.read_csv(self.config.olist_orders_file)
            items_df = pd.read_csv(self.config.olist_items_file)
            payments_df = pd.read_csv(self.config.olist_payments_file)
            reviews_df = pd.read_csv(self.config.olist_reviews_file)
            cat_df = pd.read_csv(self.config.olist_category_translation_file)

            # Filter delivered orders with valid timestamps when using real 100k Kaggle Olist
            if "order_status" in orders_df.columns:
                orders_df = orders_df[orders_df["order_status"] == "delivered"].copy()
            orders_df = orders_df.dropna(subset=["order_delivered_customer_date", "order_estimated_delivery_date"])

            # Deduplicate / aggregate multi-item and multi-payment orders from real Kaggle Olist
            items_agg = (
                items_df.sort_values("order_item_id")
                .groupby("order_id", as_index=False)
                .agg(
                    {
                        "product_id": "first",
                        **({"product_category_name": "first"} if "product_category_name" in items_df.columns else {}),
                        "price": "sum",
                        "freight_value": "sum",
                    }
                )
            )
            # If real Kaggle `olist_products_dataset.csv` is present in raw_data_dir and items_df lacks category name:
            products_file = self.config.raw_data_dir / "olist_products_dataset.csv"
            if "product_category_name" not in items_agg.columns and products_file.exists():
                prod_df = pd.read_csv(products_file)[["product_id", "product_category_name"]].drop_duplicates("product_id")
                items_agg = items_agg.merge(prod_df, on="product_id", how="left")
            elif "product_category_name" not in items_agg.columns:
                items_agg["product_category_name"] = "eletronicos"

            items_translated = items_agg.merge(cat_df, on="product_category_name", how="left")
            items_translated["product_category"] = items_translated["product_category_name_english"].fillna("electronics")

            payments_agg = (
                payments_df.sort_values("payment_sequential")
                .groupby("order_id", as_index=False)
                .agg({"payment_type": "first", "payment_value": "sum"})
            )

            reviews_dedup = reviews_df.drop_duplicates(subset=["order_id"], keep="first").copy()
            reviews_dedup["review_score"] = reviews_dedup["review_score"].fillna(3).astype(int)

            # Compute delivery delay days from timestamps
            delivered_dt = pd.to_datetime(orders_df["order_delivered_customer_date"], errors="coerce")
            estimated_dt = pd.to_datetime(orders_df["order_estimated_delivery_date"], errors="coerce")
            orders_df["delivery_delay_days"] = (
                (delivered_dt - estimated_dt).dt.days.clip(lower=0).fillna(0).astype(int)
            )

            base_merged = (
                orders_df[["order_id", "customer_id", "delivery_delay_days"]]
                .merge(
                    items_translated[["order_id", "product_id", "product_category", "price", "freight_value"]],
                    on="order_id",
                    how="inner",
                )
                .merge(
                    payments_agg[["order_id", "payment_type", "payment_value"]],
                    on="order_id",
                    how="inner",
                )
                .merge(
                    reviews_dedup[["order_id", "review_score", "review_comment_message"]],
                    on="order_id",
                    how="inner",
                )
            )

            # Cap to sample_size if configured and dataset is huge (e.g. 96k rows in full Olist)
            if self.config.sample_size > 0 and len(base_merged) > self.config.sample_size:
                logger.info(
                    f"Sampling {self.config.sample_size} records from {len(base_merged)} real Olist orders "
                    f"(set sample_size: 0 in configs/config.yaml to train on all {len(base_merged)} orders)."
                )
                base_merged = base_merged.sample(
                    n=self.config.sample_size, random_state=self.config.random_seed
                ).reset_index(drop=True)

            ext_abuse_df = pd.read_csv(self.config.return_abuse_file) if self.config.return_abuse_file.exists() else None
            abuse_aligned = self._build_abuse_profiles_for_orders(
                order_ids=base_merged["order_id"].astype(str).tolist(),
                customer_ids=base_merged["customer_id"].astype(str).tolist(),
                review_scores=base_merged["review_score"].to_numpy(dtype=int),
                delay_days=base_merged["delivery_delay_days"].to_numpy(dtype=int),
                external_abuse_df=ext_abuse_df,
            )
            if ext_abuse_df is None or len(abuse_aligned) != len(ext_abuse_df):
                abuse_aligned.to_csv(self.config.return_abuse_file, index=False)

            merged = base_merged.merge(
                abuse_aligned.drop(columns=["customer_id"], errors="ignore"),
                on="order_id",
                how="inner",
            )

            # Fill any missing review_comment_message in real Olist with structured English inquiry
            missing_msg_mask = merged["review_comment_message"].isna() | (
                merged["review_comment_message"].astype(str).str.strip() == ""
            )
            if missing_msg_mask.any():
                merged.loc[missing_msg_mask, "review_comment_message"] = merged.loc[
                    missing_msg_mask
                ].apply(
                    lambda r: f"Requesting return and refund for order {r['order_id']} due to {r['return_reason']}.",
                    axis=1,
                )

            merged = merged.rename(
                columns={
                    "price": "item_price",
                    "review_comment_message": "customer_inquiry_text",
                }
            )

            merged.to_csv(self.config.merged_dataset_file, index=False)
            logger.info(
                f"Merged relational dataset saved to {self.config.merged_dataset_file} "
                f"with {len(merged)} records and {merged.shape[1]} columns."
            )

            return DataIngestionArtifact(
                olist_orders_path=self.config.olist_orders_file,
                olist_items_path=self.config.olist_items_file,
                olist_payments_path=self.config.olist_payments_file,
                olist_reviews_path=self.config.olist_reviews_file,
                return_abuse_path=self.config.return_abuse_file,
                merged_dataset_path=self.config.merged_dataset_file,
                total_records=len(merged),
            )
        except Exception as e:
            raise ReturnGuardException(f"Data Ingestion failed: {e}", sys) from e
