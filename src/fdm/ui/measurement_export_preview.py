"""Non-mutating notice for manually placed labels outside an export region."""
from __future__ import annotations

from PySide6.QtCore import QRectF

from fdm.ui.professional_rendering import effective_definition, presentation_result, styled_professional_label, professional_text_scale


def clipped_manual_labels(canvas, frame: QRectF) -> tuple[str, ...]:
    document = canvas._document
    if document is None:
        return ()
    clipped = []
    from fdm.ui.rendering import resolve_measurement_annotation
    for index, measurement in enumerate(document.measurements, 1):
        layout = measurement.annotation_layout
        if layout is None or layout.placement_mode != "manual":
            continue
        resolved = resolve_measurement_annotation(measurement, document, canvas._settings, canvas.image_to_widget)
        if resolved is not None and not frame.contains(resolved.text_rect):
            clipped.append(f"M{index}")
    professional = getattr(canvas, "_professional_controller", None)
    if professional is not None:
        results = professional.results()
        focus = professional.focus()
        scale = professional_text_scale(canvas._settings, canvas.image_to_widget)
        for index, definition in enumerate(document.professional_measurements, 1):
            layout = definition.annotation_layout
            if layout is None or layout.placement_mode != "manual":
                continue
            if definition.focus_index is not None and definition.focus_index != focus:
                continue
            result = results.get(definition.id)
            if result is None:
                continue
            # Export includes labels independently of the screen's hidden /
            # selected-only setting. Compute the current persisted layout so a
            # warning also works before the next screen paint or after edits.
            definition = effective_definition(canvas._settings, definition)
            style = canvas._settings.result_style("professional:" + definition.kind, definition.annotation_layout)
            if not style.enabled:
                continue
            result = presentation_result(document, definition, result)
            _, resolved = styled_professional_label(definition, result, index, canvas.image_to_widget, style, scale)
            if not frame.contains(resolved.text_rect):
                clipped.append(f"P{index}")
    return tuple(clipped)
