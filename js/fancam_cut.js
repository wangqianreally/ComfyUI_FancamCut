import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

app.registerExtension({
    name: "ComfyUI.FancamCut.FilePicker",
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name === "FancamAutoCutLargeVideo") {
            const onNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;

                const pathWidget = this.widgets?.find((w) => w.name === "本地视频路径_直读");

                const btn = this.addWidget("button", "📂 浏览选择本地视频 (支持4G+大视频直读)", null, async () => {
                    const oldName = btn.name;
                    btn.name = "⏳ 正在打开系统文件窗口...";
                    this.setDirtyCanvas(true, true);

                    try {
                        const resp = await api.fetchApi("/fancamcut/select_video", {
                            method: "POST",
                        });
                        const data = await resp.json();
                        if (data.status === "ok" && data.path && pathWidget) {
                            pathWidget.value = data.path;
                            if (pathWidget.callback) {
                                pathWidget.callback(data.path);
                            }
                        } else if (data.status === "error") {
                            alert("打开文件窗口失败: " + data.message);
                        }
                    } catch (err) {
                        alert("请求后端弹窗失败: " + err);
                    } finally {
                        btn.name = oldName;
                        this.setDirtyCanvas(true, true);
                    }
                });

                return r;
            };
        }
    },
});
