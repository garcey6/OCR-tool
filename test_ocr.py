"""不访问桌面或系统剪贴板的回归测试。"""
import os
import unittest
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PIL import Image
import ocr


class RecognitionTests(unittest.TestCase):
    def test_solid_image_skips_engine(self):
        with patch.object(ocr, "engine", return_value=(None, None)) as engine:
            self.assertEqual(ocr.recognize(Image.new("RGB", (500, 500), "#181818")), [])
            engine.assert_not_called()

    def test_trim_keeps_edge_pixels_and_padding(self):
        image = Image.new("RGB", (1900, 1060), "white")
        image.putpixel((1899, 0), (0, 0, 255))
        image.putpixel((1850, 50), (255, 0, 0))
        with patch.object(ocr, "ocr_with_tiles", return_value=[]) as tiles:
            ocr.recognize(image)
            pixels = tiles.call_args.args[0]
            self.assertLess(pixels.shape[1], 200)
            self.assertGreater(pixels.shape[0], 80)
            self.assertEqual(pixels[0, -1].tolist(), [255, 0, 0])
            self.assertEqual(pixels[50, -50].tolist(), [0, 0, 255])

    def test_full_hd_uses_one_vertical_band(self):
        with patch.object(ocr, "engine", return_value=(None, None)) as engine:
            ocr.ocr_with_tiles(ocr.np.zeros((1080, 1920, 3), dtype="uint8"))
            self.assertEqual(engine.call_count, 2)
            for call in engine.call_args_list:
                self.assertEqual(call.args[0].shape[0], 1080)

    def test_faint_text_survives_but_watermark_does_not(self):
        image = Image.new("RGB", (3, 1), "white")
        image.putpixel((0, 0), (220,) * 3)
        image.putpixel((1, 0), (244,) * 3)
        result = ocr.prepare_for_ocr(image).convert("L")
        self.assertLess(result.getpixel((0, 0)), 100)
        self.assertEqual(result.getpixel((1, 0)), 255)

    def test_dark_low_contrast(self):
        image = Image.new("RGB", (2, 1), (28,) * 3)
        image.putpixel((1, 0), (50,) * 3)
        self.assertEqual(ocr.prepare_for_ocr(image).convert("L").getextrema(), (0, 255))

    def test_long_overlap_and_repeated_row(self):
        def box(x, y):
            return [[x, y], [x + 300, y], [x + 300, y + 20], [x, y + 20]]

        overlap = "abcdefghijklmnopqrst"
        items = [[box(0, 0), "左" + overlap, .99],
                 [box(30, 0), overlap + "右", .98],
                 [box(0, 24), "左" + overlap, .95]]
        self.assertEqual(ocr.reading_order_lines(ocr.merge_overlaps(items)),
                         ["左" + overlap + "右", "左" + overlap])


class LiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = ocr.QApplication.instance() or ocr.QApplication([])

    def setUp(self):
        self.frame = ocr.FrameWindow()
        self.panel = ocr.ResultPanel(self.frame)
        self.panel.timer.stop()
        self.image = Image.new("RGB", (100, 100), "white")
        grab = patch.object(ocr.ImageGrab, "grab", side_effect=lambda **kw: self.image.copy())
        recognize = patch.object(ocr, "recognize", return_value=["<b>原文</b>", "第二行"])
        self.grab = grab.start()
        self.recognize = recognize.start()
        self.addCleanup(grab.stop)
        self.addCleanup(recognize.stop)

    def finish(self):
        self.assertTrue(self.panel.worker.wait(5000))
        self.app.processEvents()

    def test_unchanged_and_one_pixel_change(self):
        self.panel.tick()
        self.finish()
        self.panel.tick()
        self.finish()
        self.assertEqual(self.recognize.call_count, 1)
        self.image.putpixel((0, 0), (254, 255, 255))
        self.panel.tick()
        self.finish()
        self.assertEqual(self.recognize.call_count, 2)
        self.assertEqual(self.panel.text_edit.toPlainText(), "<b>原文</b>\n第二行")

    def test_pause_and_manual_copy(self):
        self.panel.tick()
        self.panel.toggle_pause()
        self.finish()
        self.assertEqual(self.panel.text_edit.toPlainText(), "")
        self.panel.tick()
        self.assertEqual(self.grab.call_count, 1)
        self.panel.scan_action.trigger()
        self.finish()
        self.assertTrue(self.panel.paused)
        self.panel.copy_btn.click()
        self.assertEqual(self.app.clipboard().text(), "<b>原文</b>\n第二行")

    def test_manual_refresh_and_latest_only(self):
        self.recognize.side_effect = [["第一屏"], ["第二屏"]]
        self.panel.tick()
        self.panel.tick()
        self.finish()
        self.assertEqual(self.grab.call_count, 1)
        self.panel.scan_action.trigger()
        self.finish()
        self.panel.copy_btn.click()
        self.assertEqual(self.app.clipboard().text(), "第二屏")
        self.assertEqual(self.panel.text_edit.toPlainText(), "第一屏\n第二屏")
        self.panel.clear_results()
        self.assertFalse(self.panel.copy_btn.isEnabled())

    def test_scroll_can_be_disabled(self):
        self.panel.show()
        self.panel.auto_scroll.setChecked(False)
        self.recognize.return_value = ["测试"] * 100
        self.panel.tick()
        self.finish()
        bar = self.panel.text_edit.verticalScrollBar()
        self.assertGreater(bar.maximum(), 0)
        self.assertEqual(bar.value(), 0)
        self.panel.close()

    def test_switch_click_through(self):
        self.frame.show()
        region = self.frame.region()
        for enabled in (True, False):
            self.panel.click_through.trigger()
            self.assertEqual(bool(self.frame.windowFlags() & ocr.Qt.WindowTransparentForInput),
                             enabled)
            self.assertEqual(self.frame.region(), region)
        self.frame.close()

    def test_compact_controls_and_menu(self):
        buttons = self.panel.findChildren(ocr.QPushButton)
        self.assertEqual({b.text() for b in buttons}, {"复制最新", "暂停", "更多", "×"})
        actions = {a.text(): a for a in self.panel.more_btn.menu().actions()}
        self.assertEqual(actions["立即识别"].shortcut().toString(), "F8")
        self.assertTrue(actions["自动滚动"].isChecked())
        self.assertFalse(actions["鼠标穿透"].isChecked())
        self.panel.tick()
        self.finish()
        actions["清空记录"].trigger()
        self.assertEqual(self.panel.text_edit.toPlainText(), "")
        self.assertFalse(self.panel.copy_btn.isEnabled())

    def test_release_scans_without_waiting_for_timer(self):
        self.frame.on_edge_release()
        self.finish()
        self.assertEqual(self.grab.call_count, 1)
        self.panel.toggle_pause()
        self.frame.on_edge_release()
        self.assertIsNone(self.panel.worker)

    def test_clear_and_move_discard_pending_results(self):
        self.panel.tick()
        self.panel.clear_results()
        self.finish()
        self.panel.tick()
        self.frame.move(100, 100)
        self.finish()
        self.assertEqual(self.panel.text_edit.toPlainText(), "")
        self.panel.tick()
        self.finish()
        self.assertTrue(self.panel.text_edit.toPlainText())

    def test_failure_retries_and_blank_is_cached(self):
        self.recognize.side_effect = [RuntimeError("推理失败"), []]
        for _ in range(3):
            self.panel.tick()
            self.finish()
        self.assertEqual(self.recognize.call_count, 2)
        self.assertFalse(self.panel.copy_btn.isEnabled())
