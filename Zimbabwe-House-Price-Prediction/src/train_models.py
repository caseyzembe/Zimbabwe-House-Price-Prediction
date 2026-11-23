import json
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


NUMERIC_COLUMNS = ["bedrooms", "bathrooms", "floor_area_m2", "land_area_m2"]
AREA_COLUMNS = ["floor_area_m2", "land_area_m2"]
CATEGORICAL_COLUMNS = ["city", "suburb", "property_type"]
TEXT_TOKEN_RE = re.compile(r"[a-z]{2,}")
MAX_TEXT_TOKENS = 192
IMAGE_SIZE = 16


def _parse_amenities(value):
    if not isinstance(value, str) or not value:
        return []
    try:
        amenities = json.loads(value)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid amenities_json value: {value[:80]!r}") from error
    if not isinstance(amenities, list):
        raise ValueError("amenities_json must contain a JSON list.")
    return [str(item).strip().lower() for item in amenities if str(item).strip()]


def _clean_text(value):
    text = "" if pd.isna(value) else str(value).lower()
    text = re.sub(r"\b(?:usd|us\$)\s*[\d,]+(?:\.\d+)?", " ", text)
    text = re.sub(r"\$\s*[\d,]+(?:\.\d+)?", " ", text)
    return " ".join(text.split())


def _stratification_bins(target):
    ranks = pd.Series(target).rank(method="first")
    return pd.qcut(ranks, q=min(8, len(ranks) // 3), labels=False, duplicates="drop").to_numpy()


def _prepare_numeric(data, fit_indices):
    numeric = data[NUMERIC_COLUMNS].apply(pd.to_numeric, errors="coerce")
    training = numeric.iloc[fit_indices]
    medians = training.median().fillna(0)
    bounds = {}
    for column in NUMERIC_COLUMNS:
        lower, upper = training[column].quantile([0.01, 0.99])
        if pd.isna(lower) or pd.isna(upper):
            lower = upper = medians[column]
        bounds[column] = (float(lower), float(upper))
        numeric[column] = numeric[column].fillna(medians[column]).clip(lower, upper)
        if column in AREA_COLUMNS:
            numeric[column] = np.log1p(numeric[column].clip(lower=0))
    return numeric, medians, bounds


def _split_indices(target, seed):
    indices = np.arange(len(target))
    bins = _stratification_bins(target)
    train_validation, test = train_test_split(
        indices, test_size=0.2, random_state=seed, stratify=bins
    )
    train_bins = bins[train_validation]
    train, validation = train_test_split(
        train_validation,
        test_size=0.15,
        random_state=seed,
        stratify=train_bins,
    )
    return train, validation, test


def _structured_dicts(data, fit_indices):
    numeric, medians, bounds = _prepare_numeric(data, fit_indices)
    rows = []
    for row_index, (_, row) in enumerate(data.iterrows()):
        features = {
            f"numeric:{column}": float(numeric.iloc[row_index][column])
            for column in NUMERIC_COLUMNS
        }
        for column in CATEGORICAL_COLUMNS:
            value = row.get(column)
            label = "unknown" if pd.isna(value) else str(value).strip().lower()
            features[f"{column}:{label or 'unknown'}"] = 1.0
        for amenity in _parse_amenities(row.get("amenities_json")):
            features[f"amenity:{amenity}"] = 1.0
        rows.append(features)
    return rows, {"medians": medians.to_dict(), "bounds": bounds}


def _metrics(model_name, actual, predicted, actual_log):
    predicted = np.maximum(np.asarray(predicted, dtype=float), 0)
    actual = np.asarray(actual, dtype=float)
    predicted_log = np.log1p(predicted)
    return {
        "model": model_name,
        "MAE_USD": mean_absolute_error(actual, predicted),
        "RMSE_USD": np.sqrt(mean_squared_error(actual, predicted)),
        "R2_USD": r2_score(actual, predicted),
        "MAE_log": mean_absolute_error(actual_log, predicted_log),
    }


def _image_reference(value):
    if not isinstance(value, str) or not value:
        return None
    paths = json.loads(value)
    if not isinstance(paths, list):
        raise ValueError("photo_paths_json must contain a JSON list.")
    return paths[0] if paths else None


def _load_image_features(data, project_root):
    features = np.zeros((len(data), IMAGE_SIZE * IMAGE_SIZE * 3), dtype=np.float32)
    has_image = np.zeros(len(data), dtype=bool)
    for index, value in enumerate(data.get("photo_paths_json", pd.Series(dtype=str))):
        reference = _image_reference(value)
        if not reference:
            continue
        path = (project_root / reference).resolve()
        if not path.is_relative_to(project_root.resolve()):
            raise ValueError(f"Image path escapes the project directory: {reference}")
        if not path.is_file():
            continue
        with Image.open(path) as image:
            image = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
            pixels = np.asarray(image, dtype=np.float32) / 255.0
        features[index] = pixels.reshape(-1)
        has_image[index] = True
    return features, has_image


def _multimodal_arrays(data, train_indices, project_root):
    numeric, medians, bounds = _prepare_numeric(data, train_indices)
    means = numeric.iloc[train_indices].mean()
    scales = numeric.iloc[train_indices].std().replace(0, 1).fillna(1)
    numeric = ((numeric - means) / scales).to_numpy(dtype=np.float32)

    category_vocab = {}
    category_rows = []
    amenity_rows = []
    text_rows = []
    for _, row in data.iterrows():
        categories = {}
        for column in CATEGORICAL_COLUMNS:
            value = row.get(column)
            label = "unknown" if pd.isna(value) else str(value).strip().lower()
            categories[column] = label or "unknown"
        category_rows.append(categories)
        amenity_rows.append(_parse_amenities(row.get("amenities_json")))
        text_rows.append(TEXT_TOKEN_RE.findall(_clean_text(row.get("description"))))

    for column in CATEGORICAL_COLUMNS:
        values = {category_rows[index][column] for index in train_indices}
        category_vocab[column] = {value: position for position, value in enumerate(sorted(values))}
    amenity_vocab = sorted(
        {
            amenity
            for index in train_indices
            for amenity in amenity_rows[index]
        }
    )
    feature_columns = []
    category_offsets = {}
    for column in CATEGORICAL_COLUMNS:
        category_offsets[column] = len(feature_columns)
        feature_columns.extend((column, value) for value in category_vocab[column])
    amenity_offset = len(feature_columns)
    feature_columns.extend(("amenity", value) for value in amenity_vocab)
    amenity_positions = {value: index for index, value in enumerate(amenity_vocab)}
    categorical = np.zeros((len(data), len(feature_columns)), dtype=np.float32)
    for index, categories in enumerate(category_rows):
        for column, value in categories.items():
            position = category_vocab[column].get(value)
            if position is not None:
                categorical[index, category_offsets[column] + position] = 1.0
        for amenity in amenity_rows[index]:
            position = amenity_positions.get(amenity)
            if position is not None:
                categorical[index, amenity_offset + position] = 1.0

    word_counts = {}
    for index in train_indices:
        for token in text_rows[index]:
            word_counts[token] = word_counts.get(token, 0) + 1
    vocabulary = {"<pad>": 0, "<unk>": 1}
    for token, _ in sorted(
        ((token, count) for token, count in word_counts.items() if count >= 2),
        key=lambda item: (-item[1], item[0]),
    )[:12000]:
        vocabulary[token] = len(vocabulary)
    token_ids = np.zeros((len(data), MAX_TEXT_TOKENS), dtype=np.int64)
    for index, tokens in enumerate(text_rows):
        encoded = [vocabulary.get(token, 1) for token in tokens[:MAX_TEXT_TOKENS]]
        token_ids[index, :len(encoded)] = encoded

    image_features, has_image = _load_image_features(data, project_root)
    return {
        "numeric": numeric,
        "categorical": categorical,
        "tokens": token_ids,
        "images": image_features,
        "has_image": has_image,
        "vocabulary": vocabulary,
        "category_vocab": category_vocab,
        "amenity_vocab": amenity_vocab,
        "numeric_medians": medians.to_dict(),
        "numeric_bounds": bounds,
        "numeric_means": means.to_dict(),
        "numeric_scales": scales.to_dict(),
    }


class MultimodalResidualRegressor(nn.Module):
    def __init__(self, numeric_size, category_size, vocabulary_size, image_size):
        super().__init__()
        self.text_embedding = nn.Embedding(vocabulary_size, 48, padding_idx=0)
        self.image_projection = nn.Sequential(
            nn.Linear(image_size, 48),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.fusion = nn.Sequential(
            nn.Linear(numeric_size + category_size + 48 + 48, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, numeric, categorical, tokens, images, baseline):
        mask = tokens.ne(0).unsqueeze(-1)
        embedded = self.text_embedding(tokens)
        pooled_text = (embedded * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        projected_image = self.image_projection(images)
        fused = torch.cat((numeric, categorical, pooled_text, projected_image), dim=1)
        return baseline + self.fusion(fused).squeeze(1)


def _train_multimodal(arrays, baseline_predictions_log, target_log, train, validation, test,
                      max_epochs, seed):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(1)
    model = MultimodalResidualRegressor(
        numeric_size=arrays["numeric"].shape[1],
        category_size=arrays["categorical"].shape[1],
        vocabulary_size=len(arrays["vocabulary"]),
        image_size=arrays["images"].shape[1],
    ).to(device)

    def tensor(name, dtype=torch.float32):
        return torch.as_tensor(arrays[name], dtype=dtype)

    inputs = (
        tensor("numeric"),
        tensor("categorical"),
        tensor("tokens", torch.long),
        tensor("images"),
        torch.as_tensor(baseline_predictions_log, dtype=torch.float32),
    )
    target_tensor = torch.as_tensor(target_log, dtype=torch.float32)
    train_dataset = TensorDataset(*(value[train] for value in inputs), target_tensor[train])
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_dataset, batch_size=128, shuffle=True, generator=generator)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()
    validation_tensors = tuple(value[validation].to(device) for value in inputs)
    validation_target = target_tensor[validation].to(device)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses = []
        for batch in loader:
            batch_inputs = [value.to(device) for value in batch[:-1]]
            batch_target = batch[-1].to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(*batch_inputs)
            loss = loss_fn(prediction, batch_target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        with torch.no_grad():
            validation_prediction = model(*validation_tensors)
            validation_loss = float(loss_fn(validation_prediction, validation_target).cpu())
        train_loss = float(np.mean(train_losses))
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss}
        )
        print(
            f"Epoch {epoch:02d}/{max_epochs}: train={train_loss:.4f}, "
            f"validation={validation_loss:.4f}"
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= 8:
                break

    if best_state is None:
        raise RuntimeError("Multimodal model training completed without a best checkpoint.")
    model.load_state_dict(best_state)
    model.to(device).eval()
    test_inputs = tuple(value[test].to(device) for value in inputs)
    with torch.no_grad():
        predictions_log = model(*test_inputs).cpu().numpy()
    return model, predictions_log, pd.DataFrame(history), best_epoch, device


def run_training(project_root, max_epochs=60, seed=42):
    project_root = Path(project_root).resolve()
    data_path = project_root / "reports" / "eda" / "cleaned_listings.csv"
    if not data_path.is_file():
        raise FileNotFoundError(f"Cleaned listing data not found: {data_path}")
    data = pd.read_csv(data_path)
    required = {"price_usd", "description", *NUMERIC_COLUMNS}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Cleaned listing data is missing columns: {sorted(missing)}")
    data["price_usd"] = pd.to_numeric(data["price_usd"], errors="coerce")
    data = data.loc[data["price_usd"].gt(0)].reset_index(drop=True)
    if len(data) < 30:
        raise ValueError(f"At least 30 positive USD listings are required; found {len(data)}.")

    target = data["price_usd"].to_numpy(dtype=np.float64)
    target_log = np.log1p(target)
    train, validation, test = _split_indices(target_log, seed)
    print(
        f"Rows: {len(data):,}; train/validation/test: "
        f"{len(train):,}/{len(validation):,}/{len(test):,}"
    )

    structured, numeric_preprocessing = _structured_dicts(data, train)
    text = data["description"].map(_clean_text).tolist()
    linear_records = []
    validation_alpha = {}
    model_name = "Linear Ridge (structured + TF-IDF)"
    train_vectorizer = DictVectorizer(sparse=True)
    train_structured = train_vectorizer.fit_transform([structured[index] for index in train])
    text_vectorizer = TfidfVectorizer(
        max_features=4000,
        min_df=2,
        ngram_range=(1, 2),
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
    )
    train_text = text_vectorizer.fit_transform([text[index] for index in train])
    scaler = StandardScaler(with_mean=False)
    train_matrix = scaler.fit_transform(hstack((train_structured, train_text)).tocsr())
    validation_matrix = scaler.transform(
        hstack(
            (
                train_vectorizer.transform([structured[index] for index in validation]),
                text_vectorizer.transform([text[index] for index in validation]),
            )
        ).tocsr()
    )
    best_alpha, best_validation_mae = None, float("inf")
    for alpha in (1.0, 10.0, 50.0):
        candidate = Ridge(alpha=alpha)
        candidate.fit(train_matrix, target_log[train])
        validation_prediction = np.expm1(candidate.predict(validation_matrix))
        mae = mean_absolute_error(target[validation], np.maximum(validation_prediction, 0))
        validation_alpha[alpha] = mae
        if mae < best_validation_mae:
            best_alpha, best_validation_mae = alpha, mae

    linear_model = Ridge(alpha=best_alpha).fit(train_matrix, target_log[train])
    test_matrix = scaler.transform(
        hstack(
            (
                train_vectorizer.transform([structured[index] for index in test]),
                text_vectorizer.transform([text[index] for index in test]),
            )
        ).tocsr()
    )
    linear_prediction_log = linear_model.predict(test_matrix)
    linear_prediction = np.maximum(np.expm1(linear_prediction_log), 0)
    linear_metrics = _metrics(
        model_name, target[test], linear_prediction, target_log[test]
    )
    linear_records.append(linear_metrics)

    arrays = _multimodal_arrays(data, train, project_root)
    print(f"Listings with a local image: {int(arrays['has_image'].sum()):,}/{len(data):,}")
    baseline_all = np.zeros(len(data), dtype=np.float32)
    baseline_all[validation] = linear_model.predict(validation_matrix)
    baseline_all[test] = linear_prediction_log
    from sklearn.model_selection import KFold

    cross_validation = KFold(n_splits=5, shuffle=True, random_state=seed)
    for fit_positions, held_positions in cross_validation.split(train):
        fold_model = Ridge(alpha=best_alpha).fit(
            train_matrix[fit_positions], target_log[train[fit_positions]]
        )
        baseline_all[train[held_positions]] = fold_model.predict(
            train_matrix[held_positions]
        )

    multimodal_name = "Multimodal image + text embeddings + MLP"
    multimodal_model, multimodal_prediction_log, history, best_epoch, device = _train_multimodal(
        arrays, baseline_all, target_log, train, validation, test, max_epochs, seed
    )
    multimodal_prediction = np.maximum(np.expm1(multimodal_prediction_log), 0)
    multimodal_metrics = _metrics(
        multimodal_name, target[test], multimodal_prediction, target_log[test]
    )
    linear_records.append(multimodal_metrics)
    metrics = pd.DataFrame(linear_records).sort_values("MAE_USD").reset_index(drop=True)
    predictions = pd.DataFrame(
        {
            "row_index": test,
            "listing_id": data.iloc[test].get("listing_id", pd.Series(test)).to_numpy(),
            "actual_price_usd": target[test],
            "linear_prediction_usd": linear_prediction,
            "multimodal_prediction_usd": multimodal_prediction,
        }
    )

    reports_dir = project_root / "reports" / "modeling"
    models_dir = project_root / "models"
    cache_dir = models_dir / "cache"
    reports_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "metrics": reports_dir / "model_comparison.csv",
        "predictions": reports_dir / "test_predictions.csv",
        "training_history": reports_dir / "training_history.csv",
        "prediction_plot": reports_dir / "actual_vs_predicted.png",
        "history_plot": reports_dir / "training_history.png",
        "linear_model": models_dir / "linear_baseline.joblib",
        "multimodal_model": models_dir / "multimodal_fusion.pt",
        "metadata": models_dir / "model_metadata.json",
        "image_cache": cache_dir / "image_features.npy",
    }
    metrics.to_csv(paths["metrics"], index=False)
    predictions.to_csv(paths["predictions"], index=False)
    history.to_csv(paths["training_history"], index=False)
    np.save(paths["image_cache"], arrays["images"])
    joblib.dump(
        {
            "model": linear_model,
            "structured_vectorizer": train_vectorizer,
            "text_vectorizer": text_vectorizer,
            "scaler": scaler,
            "numeric_columns": NUMERIC_COLUMNS,
            "categorical_columns": CATEGORICAL_COLUMNS,
            "numeric_preprocessing": numeric_preprocessing,
        },
        paths["linear_model"],
    )
    torch.save(
        {
            "state_dict": multimodal_model.state_dict(),
            "architecture": {
                "numeric_size": arrays["numeric"].shape[1],
                "category_size": arrays["categorical"].shape[1],
                "vocabulary_size": len(arrays["vocabulary"]),
                "image_size": arrays["images"].shape[1],
            },
            "vocabulary": arrays["vocabulary"],
            "category_vocab": arrays["category_vocab"],
            "amenity_vocab": arrays["amenity_vocab"],
            "numeric_medians": arrays["numeric_medians"],
            "numeric_bounds": arrays["numeric_bounds"],
            "numeric_means": arrays["numeric_means"],
            "numeric_scales": arrays["numeric_scales"],
        },
        paths["multimodal_model"],
    )
    metadata = {
        "project_root": ".",
        "target": "price_usd",
        "currency": "USD",
        "random_seed": seed,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "best_alpha": best_alpha,
        "validation_mae_by_alpha": validation_alpha,
        "best_multimodal_epoch": best_epoch,
        "device": str(device),
        "image_feature": f"RGB pixels resized to {IMAGE_SIZE}x{IMAGE_SIZE}",
        "image_rows": int(arrays["has_image"].sum()),
    }
    paths["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(target[test], linear_prediction, alpha=0.5, label="Linear Ridge")
    axes[0].scatter(target[test], multimodal_prediction, alpha=0.5, label="Multimodal")
    upper = float(max(target[test].max(), linear_prediction.max(), multimodal_prediction.max()))
    axes[0].plot([0, upper], [0, upper], color="black", linestyle="--")
    axes[0].set(title="Held-out predictions", xlabel="Actual price (USD)", ylabel="Predicted price (USD)")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["train_loss"], label="Train")
    axes[1].plot(history["epoch"], history["validation_loss"], label="Validation")
    axes[1].set(title="Multimodal training loss", xlabel="Epoch", ylabel="Smooth L1 loss")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(paths["prediction_plot"], dpi=160)
    plt.close(fig)

    history_fig, history_ax = plt.subplots(figsize=(7, 4))
    history_ax.plot(history["epoch"], history["train_loss"], label="Train")
    history_ax.plot(history["epoch"], history["validation_loss"], label="Validation")
    history_ax.set(title="Multimodal training history", xlabel="Epoch", ylabel="Smooth L1 loss")
    history_ax.legend()
    history_fig.tight_layout()
    history_fig.savefig(paths["history_plot"], dpi=160)
    plt.close(history_fig)

    print(f"Multimodal best epoch: {best_epoch}")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))
    print(f"Reports: {reports_dir}")
    print(f"Saved models: {paths['linear_model']}, {paths['multimodal_model']}")
    return {
        "metrics": metrics,
        "predictions": predictions,
        "history": history,
        "paths": paths,
    }
