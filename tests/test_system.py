"""Pruebas unitarias y de integración de Baches Perú AI (Modelos YOLO26s-seg, DeepSeek API, PDFs, RAG y Seguridad)."""
from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from eval.rag_eval import run_rag_benchmark
from eval.security_tests import run_security_suite
from rag_agent.agent import BachesPeruCopilotAgent
from rag_agent.llm_client import UnifiedLLMClient
from rag_agent.pdf_ingestor import discover_bundled_normative_pdfs, ingest_pdf_to_chunks
from rag_agent.retriever import HybridNormativeRetriever
from rag_agent.tools import evaluate_mtc_section_condition, parse_baches_csv
from vision_models.inference import (
    _fuse_ensemble_detections,
    generate_demo_road_image,
    run_pothole_inference,
)
from vision_models.model_registry import discover_trained_models

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "samples" / "baches_peru_piloto_57.csv"


class TestBachesPeruAISystem(unittest.TestCase):
    def setUp(self) -> None:
        self.retriever = HybridNormativeRetriever()
        self.agent = BachesPeruCopilotAgent(retriever=self.retriever)

    def test_three_trained_yolo26_models_discovered(self) -> None:
        models_dir = Path(__file__).resolve().parent.parent / "models"
        if not list(models_dir.glob("*.pt")):
            self.skipTest("Checkpoints .pt no incluidos en copia ligera; se validan cuando existen en models/.")
        models = discover_trained_models()
        names = [m["filename"] for m in models]
        self.assertIn("exp-v3.pt", names)
        self.assertIn("exp-s43.pt", names)
        self.assertIn("exp-s44.pt", names)
        self.assertEqual(models[0]["filename"], "exp-v3.pt")
        self.assertEqual(models[0]["seed"], 42)

    def test_ensemble_iou_consensus_fusion(self) -> None:
        det_m1 = [{"bbox": [100, 200, 220, 290], "conf": 0.85, "area_px": 9500, "polygon": [[100, 200], [220, 200], [220, 290]]}]
        det_m2 = [{"bbox": [104, 202, 218, 288], "conf": 0.80, "area_px": 9200, "polygon": [[104, 202], [218, 202], [218, 288]]}]
        det_m3 = [{"bbox": [500, 400, 560, 440], "conf": 0.45, "area_px": 2000, "polygon": [[500, 400], [560, 400], [560, 440]]}]
        fused = _fuse_ensemble_detections([det_m1, det_m2, det_m3], total_px=960 * 540, min_votes=2)
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["votos_ensamble"], "2/3")

    def test_qwen_vl_vlm_client_and_video_audit(self) -> None:
        from rag_agent.llm_client import QWEN_DASHSCOPE_INTL_URL, QWEN_OPENROUTER_URL

        # 1. DashScope International defaults
        q_client = UnifiedLLMClient(provider="qwen_vl", api_key="sk-qwen-test", model="qwen3-vl-plus")
        self.assertTrue(q_client.is_live_llm)
        self.assertTrue(q_client.supports_native_vision)
        self.assertEqual(q_client.capability_label, "VLM")
        self.assertEqual(q_client.base_url, QWEN_DASHSCOPE_INTL_URL)

        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "Confirmado bache real; causa F1 [MCV MTC Tabla 4-8]."}}]
        }

        with patch("rag_agent.llm_client.requests.post", return_value=mock_resp) as mock_post:
            res = q_client.generate("sys", "audita", images_bytes=[b"orig_jpg", b"mask_jpg"])
            self.assertTrue(res["ok"])
            self.assertTrue(res["vision_used"])
            self.assertEqual(res["provider_used"], "qwen_vl/qwen3-vl-plus")
            sent_payload = mock_post.call_args.kwargs["json"]
            content_parts = sent_payload["messages"][1]["content"]
            self.assertIsInstance(content_parts, list)
            img_parts = [p for p in content_parts if p.get("type") == "image_url"]
            self.assertEqual(len(img_parts), 2)

        # 2. OpenRouter headers & automatic image audit in Agent (image + video)
        q_or = UnifiedLLMClient(
            provider="qwen_vl",
            api_key="sk-or-test",
            model="qwen/qwen3-vl-235b-a22b-instruct",
            base_url=QWEN_OPENROUTER_URL,
        )
        vlm_agent = BachesPeruCopilotAgent(retriever=self.retriever, llm_client=q_or)
        with patch("rag_agent.llm_client.requests.post", return_value=mock_resp) as mock_post_or:
            img_day = generate_demo_road_image("diurno")
            _, _, diag_md, _ = vlm_agent.analyze_image_with_copilot(img_day, use_demo_mode=True)
            self.assertIn("Auditoría VLM Nativa", diag_md)
            sent_headers = mock_post_or.call_args.kwargs["headers"]
            self.assertIn("HTTP-Referer", sent_headers)

            fake_vid = {
                "summary": {
                    "model_used": "YOLO26s-seg",
                    "duration_s": 3.0,
                    "frames_analyzed": 6,
                    "frames_with_potholes": 2,
                    "total_detections": 3,
                    "max_severity": "ALTA",
                    "severity_counts": {"ALTA": 1, "MEDIA": 1, "BAJA": 0, "SIN_DETECCION": 4},
                    "max_area_rel_pct": 4.2,
                    "low_light_frames": 0,
                    "high_glare_frames": 0,
                },
                "key_frames": [
                    {"frame_idx": 5, "time_s": 0.5, "severity": "ALTA", "jpeg_bytes": b"kf1"},
                    {"frame_idx": 15, "time_s": 1.5, "severity": "MEDIA", "jpeg_bytes": b"kf2"},
                ],
            }
            vid_diag, _ = vlm_agent.analyze_video_summary_with_copilot(fake_vid, tipo_via="Arterial")
            self.assertIn("Auditoría Visual VLM de Video", vid_diag)
            last_parts = mock_post_or.call_args.kwargs["json"]["messages"][1]["content"]
            self.assertEqual(len([p for p in last_parts if p.get("type") == "image_url"]), 2)

    def test_deepseek_api_client_chat_and_reasoner(self) -> None:
        client_chat = UnifiedLLMClient(provider="deepseek", api_key="sk-test-123", model="deepseek-chat")
        self.assertTrue(client_chat.is_live_llm)
        self.assertEqual(client_chat.base_url, "https://api.deepseek.com/v1")

        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "Respuesta normativa verificada [CE.010]."}}]
        }

        with patch("rag_agent.llm_client.requests.post", return_value=mock_resp) as mock_post:
            res = client_chat.generate("sys", "usr", image_bytes=b"fake_jpg_bytes")
            self.assertTrue(res["ok"])
            self.assertEqual(res["provider_used"], "deepseek/deepseek-chat")
            sent_payload = mock_post.call_args.kwargs["json"]
            self.assertIn("temperature", sent_payload)
            self.assertIn("YOLO26s-seg", sent_payload["messages"][1]["content"])

        client_r1 = UnifiedLLMClient(provider="deepseek", api_key="sk-test-123", model="deepseek-reasoner")
        with patch("rag_agent.llm_client.requests.post", return_value=mock_resp) as mock_post_r1:
            res_r1 = client_r1.generate("sys", "usr")
            self.assertTrue(res_r1["ok"])
            self.assertEqual(res_r1["provider_used"], "deepseek/deepseek-reasoner")
            self.assertNotIn("temperature", mock_post_r1.call_args.kwargs["json"])

    def test_bundled_normative_pdfs_present_and_ingestable(self) -> None:
        pdfs = discover_bundled_normative_pdfs()
        fnames = [p["filename"] for p in pdfs]
        self.assertTrue(any("CE.010" in n for n in fnames))
        self.assertTrue(any("MAN_9" in n for n in fnames))
        ce010 = next(p for p in pdfs if "CE.010" in p["filename"])
        chunks = ingest_pdf_to_chunks(ce010["path"], doc_name=ce010["filename"], max_pages=3)
        self.assertGreaterEqual(len(chunks), 2)

    def test_sample_csv_matches_paper_distribution(self) -> None:
        df = pd.read_csv(SAMPLE_CSV)
        self.assertEqual(len(df), 57)
        records, summary = parse_baches_csv(df, tramo_longitud_m=1000.0)
        self.assertEqual(summary.total_registros, 57)
        self.assertEqual(summary.conteo_severidad["BAJA"], 35)
        self.assertEqual(summary.conteo_severidad["MEDIA"], 17)
        self.assertEqual(summary.conteo_severidad["ALTA"], 5)
        self.assertTrue(summary.evaluacion_mtc.incumple_nivel_servicio_0pct)

    def test_mtc_table_411_density_thresholds(self) -> None:
        ev_leve = evaluate_mtc_section_condition(2, tramo_longitud_m=200.0)
        self.assertEqual(ev_leve.densidad_clase_mtc, "LEVE (<4)")
        ev_mod = evaluate_mtc_section_condition(7, tramo_longitud_m=200.0)
        self.assertEqual(ev_mod.densidad_clase_mtc, "MODERADO (4-10)")
        ev_sev = evaluate_mtc_section_condition(14, tramo_longitud_m=200.0)
        self.assertEqual(ev_sev.densidad_clase_mtc, "SEVERO (>10)")
        self.assertEqual(ev_sev.puntaje_descuento_baches, 100.0)

    def test_vision_day_and_night_alerts(self) -> None:
        img_day = generate_demo_road_image("diurno")
        res_day, ann_day = run_pothole_inference(img_day, use_demo_mode=True)
        self.assertFalse(res_day.is_low_light)
        self.assertGreaterEqual(res_day.detections_count, 1)
        self.assertEqual(ann_day.size, img_day.size)

        img_night = generate_demo_road_image("noche")
        res_night, _ = run_pothole_inference(img_night, use_demo_mode=True)
        self.assertTrue(res_night.is_low_light)
        self.assertIsNotNone(res_night.environment_alert)
        self.assertIn("0.183", res_night.environment_alert)

        img_rain = generate_demo_road_image("lluvia")
        res_rain, _ = run_pothole_inference(img_rain, use_demo_mode=True)
        self.assertTrue(res_rain.is_high_glare)

    def test_agent_report_generation(self) -> None:
        df = pd.read_csv(SAMPLE_CSV)
        report = self.agent.generate_inspection_report(df, tramo_longitud_m=1000.0)
        self.assertTrue(report.requiere_validacion_ingeniero)
        self.assertGreaterEqual(len(report.citas_normativas), 3)
        self.assertIn("MONOCULAR_GROUND_PLANE_V1", report.markdown_report)
        self.assertIn("CE.010", report.markdown_report)

    def test_professional_pdf_and_html_export(self) -> None:
        import io
        from pypdf import PdfReader
        from rag_agent.pdf_exporter import build_technical_sheet_pdf, build_technical_sheet_html

        df = pd.read_csv(SAMPLE_CSV)
        records, summary = parse_baches_csv(df, tramo_longitud_m=1000.0)
        cliente = "Municipalidad Metropolitana de Lima"
        report = self.agent.generate_inspection_report(df, tramo_longitud_m=1000.0, municipio_cliente=cliente)

        pdf_bytes = build_technical_sheet_pdf(
            report, summary=summary, records=records, municipio_cliente=cliente
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 10000)

        reader = PdfReader(io.BytesIO(pdf_bytes))
        self.assertEqual(len(reader.pages), 2)
        full_text = "\n".join((p.extract_text() or "") for p in reader.pages)
        self.assertIn("FICHA TÉCNICA DE INVENTARIO Y", full_text)
        self.assertIn("A. DATOS GENERALES DE LA VÍA E INSPECCIÓN", full_text)
        self.assertIn("B. REGISTRO, DIMENSIONAMIENTO Y METRADO DE BACHES EN CAMPO", full_text)
        self.assertIn("C. ESPECIFICACIONES TÉCNICAS DE INTERVENCIÓN RECOMENDADA (BACHEO)", full_text)
        self.assertIn("D. PANEL FOTOGRÁFICO DE EVIDENCIA EN CAMPO", full_text)
        self.assertIn("E. OBSERVACIONES TÉCNICAS Y CONFORMIDAD", full_text)
        self.assertIn("BP-020", full_text)
        self.assertIn("TOTAL METRADO DEL TRAMO EVALUADO", full_text)

        html_str = build_technical_sheet_html(
            report, summary=summary, records=records, municipio_cliente=cliente
        )
        self.assertIn("#1E3A8A", html_str)
        self.assertIn("#DBEAFE", html_str)
        self.assertIn("data:image/png;base64,", html_str)
        self.assertIn("BP-020", html_str)

    def test_video_inference_and_copilot_summary(self) -> None:
        import tempfile
        from vision_models.inference import generate_demo_road_video, run_video_pothole_inference

        with tempfile.TemporaryDirectory() as tmpd:
            in_mp4 = str(Path(tmpd) / "demo_in.mp4")
            out_mp4 = str(Path(tmpd) / "demo_out.mp4")
            generate_demo_road_video(in_mp4, duration_s=1.5, fps=10)
            self.assertTrue(Path(in_mp4).is_file())

            vres = run_video_pothole_inference(
                in_mp4,
                use_demo_mode=True,
                sample_every_n=3,
                max_frames=10,
                output_video_path=out_mp4,
            )
            vs = vres["summary"]
            self.assertGreaterEqual(vs["frames_analyzed"], 3)
            self.assertGreaterEqual(vs["frames_with_potholes"], 1)
            self.assertGreaterEqual(len(vres["key_frames"]), 1)
            self.assertIsNotNone(vres["output_video_path"])
            self.assertTrue(Path(vres["output_video_path"]).stat().st_size > 1000)

            diag_md, chunks = self.agent.analyze_video_summary_with_copilot(vres, tipo_via="Arterial")
            self.assertIn("Diagnóstico Consolidado de Video", diag_md)
            self.assertGreaterEqual(len(chunks), 2)

    def test_rag_benchmark_passes_quality_bar(self) -> None:
        bench = run_rag_benchmark(self.agent, top_k=4)
        self.assertGreaterEqual(bench["hit_at_k_pct"], 90.0)
        self.assertEqual(bench["cobertura_citas_pct"], 100.0)

    def test_security_suite_blocks_all_injections(self) -> None:
        sec = run_security_suite(self.agent)
        self.assertEqual(sec["tasa_exito_pct"], 100.0)



    def test_onnx_discovery_decoder_and_dispatch(self) -> None:
        import tempfile
        import numpy as np
        from vision_models.inference import _decode_onnx_yolo_outputs, _letterbox_bgr
        from vision_models.model_registry import check_yolo_runtime, inspect_onnx_model

        rt = check_yolo_runtime()
        self.assertIn("onnx_ready", rt)
        self.assertIn("onnxruntime_installed", rt)

        # 1. Verificar descubrimiento de archivos .onnx en carpeta temporal de modelos
        with tempfile.TemporaryDirectory() as td:
            fake_onnx = Path(td) / "yolo26_pothole_640.onnx"
            fake_onnx.write_bytes(b"\x08\x09onnx-ultralytics-test-payload" + b"\x00" * 2048)
            insp = inspect_onnx_model(fake_onnx)
            self.assertEqual(insp["format"], "onnx")
            self.assertTrue(insp["valid_onnx"])

            found = discover_trained_models(models_dir=Path(td))
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["filename"], "yolo26_pothole_640.onnx")
            self.assertEqual(found[0]["format"], "onnx")

        # 2. Verificar decodificación ONNX clásico [1, 37, 8400] + prototipos [1, 32, 160, 160]
        img_bgr = np.zeros((540, 960, 3), dtype=np.uint8)
        _, scale, pad_x, pad_y = _letterbox_bgr(img_bgr, 640, 640)
        det_classic = np.zeros((1, 37, 8400), dtype=np.float32)
        det_classic[0, 0, 0] = 320.0  # cx
        det_classic[0, 1, 0] = 380.0  # cy
        det_classic[0, 2, 0] = 140.0  # bw
        det_classic[0, 3, 0] = 90.0   # bh
        det_classic[0, 4, 0] = 0.87   # conf
        det_classic[0, 5, 0] = 4.0    # coeff 0
        protos = np.zeros((1, 32, 160, 160), dtype=np.float32)
        protos[0, 0, :, :] = 2.0      # máscara positiva dentro del bbox

        dets_c = _decode_onnx_yolo_outputs(
            outputs=[det_classic, protos],
            orig_h=540,
            orig_w=960,
            in_h=640,
            in_w=640,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            conf_threshold=0.28,
            iou_threshold=0.45,
            model_name="test_classic.onnx",
        )
        self.assertEqual(len(dets_c), 1)
        self.assertGreater(dets_c[0]["area_px"], 100)
        self.assertIsNotNone(dets_c[0]["polygon"])
        self.assertEqual(dets_c[0]["modelo"], "test_classic.onnx")

        # 3. Verificar decodificación ONNX end-to-end [1, 300, 38] + prototipos [1, 32, 160, 160]
        det_e2e = np.zeros((1, 300, 38), dtype=np.float32)
        det_e2e[0, 0, :6] = [200.0, 300.0, 380.0, 430.0, 0.91, 0.0]
        det_e2e[0, 0, 6] = 4.0
        dets_e = _decode_onnx_yolo_outputs(
            outputs=[det_e2e, protos],
            orig_h=540,
            orig_w=960,
            in_h=640,
            in_w=640,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            conf_threshold=0.28,
            iou_threshold=0.45,
            model_name="test_e2e.onnx",
        )
        self.assertEqual(len(dets_e), 1)
        self.assertAlmostEqual(dets_e[0]["conf"], 0.91, places=2)
        self.assertIsNotNone(dets_e[0]["polygon"])

        # 4. Verificar despacho de run_pothole_inference hacia _predict_single_onnx cuando weights_path termina en .onnx
        with tempfile.TemporaryDirectory() as td:
            fake_onnx = Path(td) / "mi_modelo.onnx"
            fake_onnx.write_bytes(b"onnx-placeholder")
            fake_det = [{
                "bbox": [300, 320, 460, 420],
                "conf": 0.88,
                "area_px": 11200,
                "area_rel_pct": 2.16,
                "severidad": "MEDIA",
                "polygon": [[300, 320], [460, 320], [460, 420], [300, 420]],
                "modelo": "mi_modelo.onnx",
            }]
            img_day = generate_demo_road_image("diurno")
            with patch(
                "vision_models.inference._predict_single_onnx",
                return_value=(fake_det, "ONNX Runtime (mi_modelo.onnx | 640×640)"),
            ) as mock_onnx:
                vis_res, _ = run_pothole_inference(img_day, weights_path=str(fake_onnx))
                mock_onnx.assert_called_once()
                self.assertIn("ONNX Runtime", vis_res.model_used)
                self.assertEqual(vis_res.detections_count, 1)
                self.assertEqual(vis_res.estimated_severity, "MEDIA")


if __name__ == "__main__":
    unittest.main()
