from __future__ import annotations

import hashlib
import hmac
import io
import json
import logging
import os
import re
import secrets
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import (
    Flask,
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from werkzeug.utils import secure_filename


APP_ROOT = Path(__file__).resolve().parent
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_REQUEST_BYTES = 100 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
MAX_REFERENCE_COUNT = 8
MAX_HISTORY = 10
IMAGE_SIDES = {"note", "enhanced", "features", "reference"}

CURRENCIES = {
    "INR": "Indian Rupee",
    "USD": "US Dollar",
    "EUR": "Euro",
    "GBP": "Pound Sterling",
    "CAD": "Canadian Dollar",
    "AUD": "Australian Dollar",
    "OTHER": "Other currency",
}

DENOMINATIONS = {
    "INR": ["₹10", "₹20", "₹50", "₹100", "₹200", "₹500", "₹2000"],
    "USD": ["$1", "$2", "$5", "$10", "$20", "$50", "$100"],
    "EUR": ["€5", "€10", "€20", "€50", "€100", "€200", "€500"],
    "GBP": ["£5", "£10", "£20", "£50"],
    "CAD": ["$5", "$10", "$20", "$50", "$100"],
    "AUD": ["$5", "$10", "$20", "$50", "$100"],
}

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get("NOTECHECK_SECRET_KEY") or secrets.token_hex(32),
    MAX_CONTENT_LENGTH=MAX_REQUEST_BYTES,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
)
logging.basicConfig(level=logging.INFO)


class NoteCheckError(Exception):
    """An expected validation or local-storage error safe to show to the user."""


def data_root() -> Path:
    directory_key = hashlib.sha256(str(APP_ROOT).encode("utf-8")).hexdigest()[:24]
    return Path(tempfile.gettempdir()) / f"notecheck-{directory_key}"


def references_root() -> Path:
    return data_root() / "reference_sets"


def cache_root() -> Path:
    return data_root() / "analysis_cache"


def empty_form_values() -> dict[str, str]:
    return {
        "currency_code": "INR",
        "currency_name": "",
        "denomination": "₹500",
        "saved_set_id": "",
    }


def csrf_token() -> str:
    token = session.get("_csrf_token")
    if not isinstance(token, str):
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


@app.before_request
def protect_post_forms() -> None:
    token = csrf_token()
    if request.method == "POST":
        supplied = request.form.get("_csrf_token", "")
        if not hmac.compare_digest(token, supplied):
            abort(400, description="The form expired. Reload the page and try again.")


@app.after_request
def add_security_headers(response: Any) -> Any:
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'none'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self'; form-action 'self'; base-uri 'self'; frame-ancestors 'none'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(413)
def handle_request_error(error: Any) -> tuple[str, int]:
    code = int(error.code)
    if code == 413:
        message = "The upload is larger than the 100 MB request limit."
    else:
        message = error.description
    return render_template("error.html", code=code, message=message), code


def read_metadata(form: Any) -> dict[str, str]:
    currency_code = form.get("currency_code", "").strip().upper()
    if currency_code not in CURRENCIES:
        raise NoteCheckError("Choose a supported currency or select Other currency.")
    if currency_code == "OTHER":
        currency = form.get("currency_name", "").strip()
        if not currency or len(currency) > 32:
            raise NoteCheckError("Enter a currency code or name (up to 32 characters).")
    else:
        currency = currency_code

    denomination = form.get("denomination", "").strip()
    if not denomination or len(denomination) > 24:
        raise NoteCheckError("Enter a denomination (up to 24 characters).")
    return {
        "currency_code": currency_code,
        "currency": currency,
        "denomination": denomination,
    }


def read_uploaded_file(upload: Any) -> dict[str, Any]:
    filename = secure_filename(upload.filename or "") or "image"
    raw = upload.stream.read(MAX_IMAGE_BYTES + 1)
    if not raw:
        raise NoteCheckError(f"{filename} is empty.")
    if len(raw) > MAX_IMAGE_BYTES:
        raise NoteCheckError(f"{filename} is larger than the 20 MB limit.")
    decode_image(raw, filename)
    return {"name": filename, "bytes": raw}


def read_reference_uploads(field_name: str, label: str) -> list[dict[str, Any]]:
    uploads = [
        upload
        for upload in request.files.getlist(field_name)
        if upload and upload.filename
    ]
    if len(uploads) > MAX_REFERENCE_COUNT:
        raise NoteCheckError(
            f"Upload no more than {MAX_REFERENCE_COUNT} {label} references."
        )
    references = []
    for upload in uploads:
        image = read_uploaded_file(upload)
        image["label"] = label
        references.append(image)
    return references


def encode_png(image: np.ndarray, filename: str) -> bytes:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise NoteCheckError(f"Could not create a preview for {filename}.")
    return encoded.tobytes()


def decode_image(raw: bytes, filename: str) -> np.ndarray:
    decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise NoteCheckError(f"Could not read {filename} as an image.")
    height, width = decoded.shape[:2]
    if height * width > MAX_IMAGE_PIXELS:
        raise NoteCheckError(f"{filename} has too many pixels to process.")
    return decoded


def extract_features(raw: bytes, filename: str) -> dict[str, Any]:
    decoded = decode_image(raw, filename)
    height, width = decoded.shape[:2]
    scale = min(480 / width, 300 / height, 1.0)
    if scale < 1:
        decoded = cv2.resize(
            decoded,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    gray = cv2.cvtColor(decoded, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)
    detector = cv2.ORB_create(
        nfeatures=1200,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=15,
        fastThreshold=12,
    )
    keypoints, descriptors = detector.detectAndCompute(enhanced, None)
    feature_preview = cv2.drawKeypoints(
        enhanced,
        keypoints or [],
        None,
        color=(118, 238, 183),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    return {
        "name": filename,
        "keypoints": keypoints or [],
        "descriptors": descriptors,
        "shape": enhanced.shape[:2],
        "image_png": encode_png(decoded, filename),
        "enhanced_png": encode_png(enhanced, filename),
        "feature_png": encode_png(feature_preview, filename),
    }


def assess_image_quality(raw: bytes, filename: str) -> dict[str, Any]:
    image = decode_image(raw, filename)
    original_height, original_width = image.shape[:2]
    scale = min(480 / original_width, 300 / original_height, 1.0)
    if scale < 1:
        image = cv2.resize(
            image,
            (max(1, round(original_width * scale)), max(1, round(original_height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    issues = []
    if brightness < 50:
        issues.append("The image looks quite dark; more even lighting may help.")
    elif brightness > 220:
        issues.append("The image looks very bright; reduce glare and highlights if possible.")
    if sharpness < 35:
        issues.append("The image may be soft or out of focus; try a steadier, sharper photo.")
    return {
        "width": original_width,
        "height": original_height,
        "brightness": brightness,
        "sharpness": sharpness,
        "issues": issues,
        "summary": (
            "Review the image tips before relying on this comparison."
            if issues
            else "No obvious lighting or focus issue detected by these rough checks."
        ),
    }


def feature_match(query: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    query_descriptors = query["descriptors"]
    reference_descriptors = reference["descriptors"]
    if (
        query_descriptors is None
        or reference_descriptors is None
        or len(query_descriptors) < 2
        or len(reference_descriptors) < 2
    ):
        return {
            "score": 0.0,
            "matches": 0,
            "coverage": 0.0,
            "reference": reference,
        }

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    forward = matcher.knnMatch(query_descriptors, reference_descriptors, k=2)
    reverse = matcher.knnMatch(reference_descriptors, query_descriptors, k=2)
    reverse_best: dict[int, int] = {}
    for pair in reverse:
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            reverse_best[pair[0].queryIdx] = pair[0].trainIdx

    matches = [
        pair[0]
        for pair in forward
        if len(pair) == 2
        and pair[0].distance < 0.75 * pair[1].distance
        and reverse_best.get(pair[0].trainIdx) == pair[0].queryIdx
    ]
    height, width = query["shape"]
    cells = set()
    for match in matches:
        point_x, point_y = query["keypoints"][match.queryIdx].pt
        column = min(3, int(point_x * 4 / width))
        row = min(3, int(point_y * 4 / height))
        cells.add((column, row))

    coverage = len(cells) / 16
    feature_ratio = len(matches) / max(
        1, min(len(query_descriptors), len(reference_descriptors))
    )
    return {
        "score": min(100.0, feature_ratio * 100 * (0.65 + coverage * 0.35)),
        "matches": len(matches),
        "coverage": coverage,
        "reference": reference,
    }


def compare_group(
    query: dict[str, Any], references: list[dict[str, Any]]
) -> dict[str, Any]:
    comparisons = [feature_match(query, reference) for reference in references]
    comparisons.sort(key=lambda result: result["score"], reverse=True)
    top = comparisons[:3]
    best = top[0]
    return {
        "score": sum(result["score"] for result in top) / len(top),
        "matches": best["matches"],
        "coverage": best["coverage"],
        "reference": best["reference"],
    }


def classify_result(
    genuine: dict[str, Any], counterfeit: dict[str, Any] | None
) -> tuple[str, str]:
    genuine_usable = genuine["matches"] >= 8 and genuine["score"] >= 1.5
    counterfeit_usable = (
        counterfeit is not None
        and counterfeit["matches"] >= 8
        and counterfeit["score"] >= 1.5
    )
    if genuine_usable and (
        not counterfeit_usable
        or genuine["score"] >= counterfeit["score"] * 1.2
    ):
        return (
            "Matches genuine references",
            "The note image shares visual features with the genuine reference "
            f"“{genuine['reference']['name']}”. This indicates image similarity "
            "only; it does not verify authenticity.",
        )
    if counterfeit_usable and counterfeit["score"] >= genuine["score"] * 1.2:
        return (
            "Matches counterfeit references",
            "The note image shares visual features with the counterfeit reference "
            f"“{counterfeit['reference']['name']}”. This is a similarity flag, "
            "not proof that the note is counterfeit.",
        )
    if genuine_usable or counterfeit_usable:
        return (
            "Inconclusive",
            "The best genuine and counterfeit reference comparisons are too close "
            "to distinguish reliably. Add clearer, representative references.",
        )
    return (
        "Inconclusive",
        "The image did not produce a sufficiently clear match to the available "
        "references. Try a sharper, well-lit image and add more reference examples.",
    )


def collection_folder(collection_id: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{32}", collection_id):
        raise NoteCheckError("Invalid saved reference set.")
    return references_root() / collection_id


def list_reference_sets() -> list[dict[str, Any]]:
    root = references_root()
    if not root.exists():
        return []
    collections = []
    for metadata_path in root.glob("*/collection.json"):
        try:
            collection = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise NoteCheckError("Could not read a saved reference set.") from error
        if (
            not isinstance(collection, dict)
            or collection.get("id") != metadata_path.parent.name
            or not isinstance(collection.get("items"), list)
            or not all(
                key in collection
                for key in ("currency", "denomination", "saved_at")
            )
        ):
            raise NoteCheckError("Saved reference set metadata is invalid.")
        collections.append(collection)
    return sorted(
        collections, key=lambda collection: collection["saved_at"], reverse=True
    )


def read_reference_set(
    collection_id: str,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    folder = collection_folder(collection_id)
    metadata_path = folder / "collection.json"
    if not metadata_path.is_file():
        raise NoteCheckError("The selected reference set was not found.")
    try:
        collection = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise NoteCheckError("Could not read the selected reference set.") from error
    if (
        not isinstance(collection, dict)
        or collection.get("id") != collection_id
        or not isinstance(collection.get("items"), list)
        or not all(key in collection for key in ("currency", "denomination"))
    ):
        raise NoteCheckError("Saved reference set metadata is invalid.")

    groups: dict[str, list[dict[str, Any]]] = {
        "genuine": [],
        "counterfeit": [],
    }
    for item in collection["items"]:
        if not isinstance(item, dict):
            raise NoteCheckError("The saved reference set contains an invalid image.")
        label = item.get("label")
        filename = item.get("filename")
        if (
            label not in groups
            or not isinstance(filename, str)
            or not re.fullmatch(r"(?:genuine|counterfeit)_[a-f0-9]{24}\.bin", filename)
        ):
            raise NoteCheckError("The saved reference set contains an invalid image.")
        image_path = folder / filename
        try:
            raw = image_path.read_bytes()
        except OSError as error:
            raise NoteCheckError("A saved reference image is missing.") from error
        groups[label].append(
            {"name": str(item.get("name", "reference")), "bytes": raw, "label": label}
        )
        if len(groups[label]) > MAX_REFERENCE_COUNT:
            raise NoteCheckError(
                f"The saved set contains more than {MAX_REFERENCE_COUNT} {label} references."
            )
    return collection, groups


def save_reference_set(
    metadata: dict[str, str],
    genuine: list[dict[str, Any]],
    counterfeit: list[dict[str, Any]],
) -> dict[str, Any]:
    if not genuine:
        raise NoteCheckError("At least one genuine reference is required to save a set.")
    folder = references_root() / uuid.uuid4().hex
    try:
        folder.mkdir(parents=True, mode=0o700)
        items = []
        for label, images in (("genuine", genuine), ("counterfeit", counterfeit)):
            for image in images:
                filename = f"{label}_{secrets.token_hex(12)}.bin"
                (folder / filename).write_bytes(image["bytes"])
                items.append(
                    {"label": label, "filename": filename, "name": image["name"]}
                )
        collection = {
            "id": folder.name,
            "currency": metadata["currency"],
            "denomination": metadata["denomination"],
            "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "items": items,
        }
        temporary = folder / "collection.json.tmp"
        temporary.write_text(
            json.dumps(collection, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(folder / "collection.json")
        return collection
    except OSError as error:
        shutil.rmtree(folder, ignore_errors=True)
        raise NoteCheckError("Could not save the reference set on this device.") from error


def delete_reference_set(collection_id: str) -> None:
    folder = collection_folder(collection_id)
    if not folder.is_dir():
        raise NoteCheckError("The selected reference set no longer exists.")
    try:
        shutil.rmtree(folder)
    except OSError as error:
        raise NoteCheckError("Could not remove the saved reference set.") from error


def current_cache_folder(create: bool = False) -> Path:
    cache_id = session.get("_cache_id")
    if not isinstance(cache_id, str) or not re.fullmatch(r"[a-f0-9]{32}", cache_id):
        cache_id = uuid.uuid4().hex
        session["_cache_id"] = cache_id
    folder = cache_root() / cache_id
    if create:
        folder.mkdir(parents=True, exist_ok=True)
    return folder


def store_previews(analysis_id: str, images: dict[str, bytes]) -> None:
    folder = current_cache_folder(create=True) / analysis_id
    folder.mkdir(mode=0o700)
    try:
        for name, raw in images.items():
            if name not in IMAGE_SIDES:
                raise NoteCheckError("Invalid analysis image.")
            temporary = folder / f"{name}.png.tmp"
            temporary.write_bytes(raw)
            temporary.replace(folder / f"{name}.png")
    except OSError as error:
        shutil.rmtree(folder, ignore_errors=True)
        raise NoteCheckError("Could not save the analysis previews.") from error


def remove_analysis_previews(analysis_id: str) -> None:
    if isinstance(analysis_id, str) and re.fullmatch(r"[a-f0-9]{32}", analysis_id):
        analysis_folder = current_cache_folder() / analysis_id
        if analysis_folder.exists():
            try:
                shutil.rmtree(analysis_folder)
            except OSError as error:
                raise NoteCheckError("Could not clear the cached analysis images.") from error


def clear_analysis_previews() -> None:
    analysis = session.get("analysis")
    if isinstance(analysis, dict):
        analysis_id = analysis.get("id")
        if isinstance(analysis_id, str):
            remove_analysis_previews(analysis_id)


def report_text(entry: dict[str, Any]) -> str:
    counterfeit_score = (
        "Not provided"
        if entry["counterfeit_score"] is None
        else f"{entry['counterfeit_score']:.1f}%"
    )
    return "\r\n".join(
        [
            "NoteCheck — Experimental Image Comparison Report",
            f"Date: {entry['timestamp']}",
            f"Note image: {entry['note_name']}",
            f"Currency: {entry['currency']}",
            f"Denomination: {entry['denomination']}",
            f"Screening result: {entry['result']}",
            f"Best reference: {entry['reference_name']}",
            f"Best reference match: {entry['score']:.1f}%",
            f"Matched features: {entry['matches']}",
            f"Feature coverage: {entry['coverage'] * 100:.0f}%",
            f"Note image dimensions: {entry['quality']['width']} × {entry['quality']['height']} pixels",
            f"Average brightness: {entry['quality']['brightness']:.1f} / 255",
            f"Estimated sharpness: {entry['quality']['sharpness']:.1f} (Laplacian variance)",
            *(
                ["Image quality notes: " + " ".join(entry["quality"]["issues"])]
                if entry["quality"]["issues"]
                else ["Image quality notes: No obvious lighting or focus issue detected by rough checks."]
            ),
            f"Genuine reference score: {entry['genuine_score']:.1f}%",
            f"Counterfeit reference score: {counterfeit_score}",
            "",
            entry["summary"],
            "",
            "Important: This experimental image-matching aid does not authenticate "
            "banknotes. Similarity is not proof of authenticity or counterfeiting. "
            "Verify official security features and consult a bank or issuing authority.",
        ]
    )


@app.get("/")
def index() -> str:
    values = session.get("form_values", empty_form_values())
    if request.args.get("set_id"):
        values = {**values, "saved_set_id": request.args["set_id"]}
    try:
        collections = list_reference_sets()
    except NoteCheckError as error:
        collections = []
        flash(str(error), "error")

    matching_collections = [
        collection
        for collection in collections
        if collection["currency"].casefold()
        in {
            values.get("currency_code", "").casefold(),
            values.get("currency_name", "").casefold(),
        }
        and collection["denomination"].casefold()
        == values.get("denomination", "").casefold()
    ]
    try:
        zoom = max(50, min(200, int(request.args.get("zoom", "100"))))
    except ValueError:
        zoom = 100
    return render_template(
        "index.html",
        currencies=CURRENCIES,
        denominations=DENOMINATIONS,
        form_values=values,
        matching_collections=matching_collections,
        collections=collections,
        analysis=session.get("analysis"),
        history=session.get("history", []),
        zoom=zoom,
        csrf_token=csrf_token(),
    )


@app.get("/guide")
def guide() -> str:
    return render_template("guide.html")


@app.post("/")
def post_index() -> Any:
    action = request.form.get("action", "")
    try:
        if action in {"analyze", "save"}:
            metadata = read_metadata(request.form)
            genuine_uploads = read_reference_uploads("genuine_images[]", "genuine")
            counterfeit_uploads = read_reference_uploads(
                "counterfeit_images[]", "counterfeit"
            )
            session["form_values"] = {
                "currency_code": metadata["currency_code"],
                "currency_name": (
                    metadata["currency"] if metadata["currency_code"] == "OTHER" else ""
                ),
                "denomination": metadata["denomination"],
                "saved_set_id": request.form.get("saved_set_id", "").strip(),
            }

            if action == "save":
                collection = save_reference_set(
                    metadata, genuine_uploads, counterfeit_uploads
                )
                flash(
                    f"Saved {len(collection['items'])} reference image(s) on this device."
                )
                return redirect(
                    url_for("index", set_id=collection["id"], _anchor="reference-sets"),
                    code=303,
                )

            note_upload = request.files.get("note_image")
            if note_upload is None or not note_upload.filename:
                raise NoteCheckError("Choose a note image before analyzing.")
            note = read_uploaded_file(note_upload)
            quality = assess_image_quality(note["bytes"], note["name"])
            query = extract_features(note["bytes"], note["name"])
            if not query["keypoints"]:
                raise NoteCheckError(
                    "No usable image features were found. Try a sharper, well-lit image."
                )
            groups: dict[str, list[dict[str, Any]]] = {
                "genuine": [],
                "counterfeit": [],
            }
            saved_set_id = session["form_values"]["saved_set_id"]
            if saved_set_id:
                collection, groups = read_reference_set(saved_set_id)
                if (
                    collection["currency"].casefold() != metadata["currency"].casefold()
                    or collection["denomination"].casefold()
                    != metadata["denomination"].casefold()
                ):
                    raise NoteCheckError(
                        "The saved reference set does not match the selected note details."
                    )
            if genuine_uploads:
                groups["genuine"] = genuine_uploads
            if counterfeit_uploads:
                groups["counterfeit"] = counterfeit_uploads
            if not groups["genuine"]:
                raise NoteCheckError(
                    "Add a genuine reference image or select a saved genuine reference set."
                )

            genuine_features = [
                extract_features(image["bytes"], image["name"])
                for image in groups["genuine"]
            ]
            for feature, source in zip(genuine_features, groups["genuine"]):
                feature["name"] = source["name"]
            genuine_result = compare_group(query, genuine_features)

            counterfeit_result = None
            if groups["counterfeit"]:
                counterfeit_features = [
                    extract_features(image["bytes"], image["name"])
                    for image in groups["counterfeit"]
                ]
                for feature, source in zip(counterfeit_features, groups["counterfeit"]):
                    feature["name"] = source["name"]
                counterfeit_result = compare_group(query, counterfeit_features)

            result, summary = classify_result(genuine_result, counterfeit_result)
            best = genuine_result
            if (
                counterfeit_result is not None
                and counterfeit_result["score"] > genuine_result["score"]
            ):
                best = counterfeit_result

            analysis_id = uuid.uuid4().hex
            previous_analysis = session.get("analysis")
            store_previews(
                analysis_id,
                {
                    "note": query["image_png"],
                    "enhanced": query["enhanced_png"],
                    "features": query["feature_png"],
                    "reference": best["reference"]["image_png"],
                },
            )
            if isinstance(previous_analysis, dict):
                previous_id = previous_analysis.get("id")
                if isinstance(previous_id, str) and previous_id != analysis_id:
                    try:
                        remove_analysis_previews(previous_id)
                    except NoteCheckError:
                        remove_analysis_previews(analysis_id)
                        raise
            entry = {
                "id": analysis_id,
                "timestamp": datetime.now(timezone.utc)
                .astimezone()
                .strftime("%Y-%m-%d %H:%M:%S %Z"),
                "note_name": note["name"],
                "quality": quality,
                "currency": metadata["currency"],
                "denomination": metadata["denomination"],
                "result": result,
                "summary": summary,
                "reference_name": best["reference"]["name"],
                "score": best["score"],
                "matches": best["matches"],
                "coverage": best["coverage"],
                "genuine_score": genuine_result["score"],
                "counterfeit_score": (
                    counterfeit_result["score"] if counterfeit_result else None
                ),
            }
            session["analysis"] = entry
            session["history"] = ([entry] + session.get("history", []))[:MAX_HISTORY]
            flash("Image comparison complete.")
            return redirect(url_for("index", _anchor="results"), code=303)
        if action == "delete":
            if request.form.get("confirm_delete") != "yes":
                raise NoteCheckError("Confirm that you want to delete this saved set.")
            collection_id = request.form.get("collection_id", "")
            delete_reference_set(collection_id)
            values = session.get("form_values", empty_form_values())
            if values.get("saved_set_id") == collection_id:
                values["saved_set_id"] = ""
                session["form_values"] = values
            flash("Saved reference set deleted from this device.")
            return redirect(url_for("index", _anchor="reference-sets"), code=303)
        if action == "clear-history":
            clear_analysis_previews()
            session["history"] = []
            session.pop("analysis", None)
            flash("Analysis history cleared for this session.")
            return redirect(url_for("index"), code=303)
        raise NoteCheckError("Unknown form action.")
    except NoteCheckError as error:
        flash(str(error), "error")
        return redirect(url_for("index", _anchor="workflow"), code=303)
    except (OSError, cv2.error, json.JSONDecodeError):
        current_app.logger.exception("NoteCheck could not complete the requested operation.")
        flash(
            "The local app could not complete this operation. Check available disk space "
            "and try a different image.",
            "error",
        )
        return redirect(url_for("index", _anchor="workflow"), code=303)


@app.get("/image/<name>")
def analysis_image(name: str) -> Any:
    if name not in IMAGE_SIDES:
        abort(404)
    analysis = session.get("analysis")
    if not isinstance(analysis, dict):
        abort(404)
    image_path = (
        current_cache_folder()
        / analysis.get("id", "")
        / f"{name}.png"
    )
    if not image_path.is_file():
        abort(404)
    try:
        image_bytes = image_path.read_bytes()
    except OSError:
        abort(404)
    return send_file(io.BytesIO(image_bytes), mimetype="image/png")


@app.get("/report/<report_id>")
def download_report(report_id: str) -> Any:
    entry = next(
        (
            item
            for item in session.get("history", [])
            if item.get("id") == report_id
        ),
        None,
    )
    if entry is None:
        abort(404)
    report = report_text(entry).encode("utf-8")
    return send_file(
        io.BytesIO(report),
        mimetype="text/plain; charset=utf-8",
        as_attachment=True,
        download_name=f"notecheck-report-{report_id[:8]}.txt",
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
