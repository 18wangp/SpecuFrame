# Third-party notices

SpecuFrame incorporates the following components. The linked license files are included in this repository and in the Python distribution.

| Source | Use in SpecuFrame | Notice |
|---|---|---|
| [MobileAgent v3.5](https://github.com/X-PLUG/MobileAgent/tree/main/Mobile-Agent-v3.5/mobile_use) | Adapted Android package mappings, action vocabulary and ADB utilities in `src/specuframe/device/` and `src/specuframe/common/actions.py` | [MIT · mPLUG](src/specuframe/device/MobileAgent-LICENSE) |
| [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) | Adapted helper components including Files, web tools and prompt sections in `src/specuframe/helper/native/` | [MIT · DeepSeek](src/specuframe/helper/native/vendor/DSH-LICENSE) |
| [turndown 7.2.4](https://www.npmjs.com/package/turndown/v/7.2.4) | HTML conversion in the bundled web renderer | [MIT](src/specuframe/helper/native/vendor/turndown-LICENSE) |
| [@joplin/turndown-plugin-gfm 1.0.67](https://www.npmjs.com/package/@joplin/turndown-plugin-gfm/v/1.0.67) | Markdown extensions in the same bundle | [MIT](src/specuframe/helper/native/vendor/@joplin_turndown-plugin-gfm-LICENSE) |
| [@mixmark-io/domino 2.2.0](https://www.npmjs.com/package/@mixmark-io/domino/v/2.2.0) | HTML DOM implementation in the same bundle | [BSD-style terms](src/specuframe/helper/native/vendor/domino-LICENSE) |

The Python backend communicates with separately deployed Android services. The Android application, device bridge, scrcpy server, GPU runtimes, model weights and OCR engines are outside this distribution.
