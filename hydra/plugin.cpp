// The Pika Hydra delegate. It copies what Hydra hands it into the Rust renderer (pika.h).

#include "buffer.h"
#include "pika.h"
#include "prims.h"
#include "report.h"

#include <pxr/base/tf/staticTokens.h>
#include <pxr/imaging/cameraUtil/framing.h>
#include <pxr/imaging/hd/camera.h>
#include <pxr/imaging/hd/instancer.h>
#include <pxr/imaging/hd/renderDelegate.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/renderPass.h>
#include <pxr/imaging/hd/renderPassState.h>
#include <pxr/imaging/hd/rendererPlugin.h>
#include <pxr/imaging/hd/rendererPluginRegistry.h>
#include <pxr/imaging/hd/resourceRegistry.h>
#include <pxr/imaging/hd/retainedDataSource.h>
#include <pxr/imaging/hd/sceneIndexPluginRegistry.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hdsi/lightLinkingSceneIndex.h>

#include <algorithm>
#include <string>
#include <vector>

PXR_NAMESPACE_OPEN_SCOPE

namespace {

TF_DEFINE_PRIVATE_TOKENS(_tokens,
                         ((textureCap, "pika:textureCap"))((shadowPool, "pika:shadowPool"))(
                             (sunThreshold, "pika:sunThreshold"))(
                             (occlusionDistance, "pika:occlusionDistance"))(renderMode));

class PikaRenderPass final : public HdRenderPass {
public:
    PikaRenderPass(HdRenderIndex *index, HdRprimCollection const &collection, Pika &pika)
        : HdRenderPass(index, collection), _pika(pika) {}

    // usdview re-renders an unconverged pass only while paused, usdrecord and husk until it is, so
    // playback overlaps frames and a still is always the current frame.
    bool IsConverged() const override { return _converged; }

protected:
    void _Execute(HdRenderPassStateSharedPtr const &state,
                  TfTokenVector const &renderTags) override {
        pika_renderer *renderer = _pika.renderer();
        if (!renderer)
            return;
        if (!state->GetCamera()) {
            fail("the render pass has no camera");
            return;
        }
        pika_frame frame = {};
        std::copy_n(state->GetWorldToViewMatrix().data(), 16, frame.world_to_view);
        HdRenderDelegate const *delegate = GetRenderIndex()->GetRenderDelegate();
        int cap = delegate->GetRenderSetting<int>(_tokens->textureCap, 0);
        frame.texture_cap = uint32_t(std::max(cap, 0));
        int pool = delegate->GetRenderSetting<int>(_tokens->shadowPool, 256);
        frame.shadow_pool = uint32_t(std::max(pool, 0));
        // usdview sends a double, husk a float.
        VtValue sun = VtValue::Cast<float>(delegate->GetRenderSetting(_tokens->sunThreshold));
        frame.sun_threshold = sun.IsEmpty() ? 10.0f : sun.UncheckedGet<float>();
        // 1.5 matches Karma with bounces on scenes/look/occlusion.usda, standing in for them.
        VtValue distance =
            VtValue::Cast<float>(delegate->GetRenderSetting(_tokens->occlusionDistance));
        frame.occlusion_distance =
            distance.IsEmpty() ? 1.5f : std::max(distance.UncheckedGet<float>(), 0.0f);
        // Unsent is shown, as Storm reads it. Solaris never sends it.
        frame.dome_light_camera_visibility = delegate->GetRenderSetting<bool>(
            HdRenderSettingsTokens->domeLightCameraVisibility, true);
        // usdrecord says so with enableInteractive, husk with its own renderMode.
        frame.batch =
            !delegate->GetRenderSetting<bool>(HdRenderSettingsTokens->enableInteractive, true) ||
            TfStringify(delegate->GetRenderSetting(_tokens->renderMode)) == "batch";
        std::copy_n(state->GetProjectionMatrix().data(), 16, frame.projection);
        GfVec4f clear(0.0f);
        PikaRenderBuffer *first = nullptr;
        for (HdRenderPassAovBinding const &aov : state->GetAovBindings()) {
            pika_aov *slot = aov.aovName == HdAovTokens->color    ? &frame.color
                             : aov.aovName == HdAovTokens->depth  ? &frame.depth
                             : aov.aovName == HdAovTokens->normal ? &frame.normal
                                                                  : nullptr;
            if (!slot)
                continue;
            HdRenderBuffer *bound = aov.renderBuffer;
            if (!bound)
                bound = static_cast<HdRenderBuffer *>(GetRenderIndex()->GetBprim(
                    HdPrimTypeTokens->renderBuffer, aov.renderBufferId));
            auto *buffer = static_cast<PikaRenderBuffer *>(bound);
            if (!buffer)
                continue;
            slot->format = buffer->FormatName();
            if (first && (buffer->GetWidth() != first->GetWidth() ||
                          buffer->GetHeight() != first->GetHeight())) {
                fail("the " + aov.aovName.GetString() + " render buffer's size differs from " +
                     "the other AOVs'");
                continue;
            }
            first = buffer;
            slot->pixels = buffer->Data().data();
            slot->len = buffer->Data().size();
            if (aov.aovName == HdAovTokens->color && aov.clearValue.IsHolding<GfVec4f>())
                clear = aov.clearValue.UncheckedGet<GfVec4f>();
        }
        if (!first)
            return;
        frame.width = first->GetWidth();
        frame.height = first->GetHeight();
        std::copy_n(clear.data(), 4, frame.clear_color);

        CameraUtilFraming const &framing = state->GetFraming();
        if (framing.IsValid()) {
            GfRect2i const &window = framing.dataWindow;
            frame.window[0] = window.GetMinX();
            frame.window[1] = window.GetMinY();
            frame.window[2] = window.GetWidth();
            frame.window[3] = window.GetHeight();
        } else {
            // The deprecated viewport counts y up from the bottom row.
            GfVec4f const &viewport = state->GetViewport();
            // husk renders a dataWindowNDC by sizing the buffers to the window and placing the
            // viewport in the full image, whose size isn't in the pass, so it can't be framed.
            if (viewport[0] < 0 || viewport[1] < 0 || viewport[0] + viewport[2] > frame.width ||
                viewport[1] + viewport[3] > frame.height) {
                fail("the viewport lies outside the render buffers, as husk sets it for a "
                     "dataWindowNDC, which Pika does not support yet");
                return;
            }
            frame.window[0] = int(viewport[0]);
            frame.window[1] = int(frame.height - viewport[1] - viewport[3]);
            frame.window[2] = int(viewport[2]);
            frame.window[3] = int(viewport[3]);
        }
        std::vector<const char *> tags;
        for (TfToken const &tag : renderTags)
            tags.push_back(tag.GetText());
        frame.render_tags = tags.data();
        frame.render_tag_count = tags.size();
        _converged = true;
        _pika.report(pika_render(renderer, &frame, &_converged), "render");
    }

private:
    Pika &_pika;
    bool _converged = true;
};

class PikaRenderDelegate final : public HdRenderDelegate {
public:
    PikaRenderDelegate() { _PopulateDefaultSettings(_settings); }
    explicit PikaRenderDelegate(HdRenderSettingsMap const &settings)
        : HdRenderDelegate(settings) {
        _PopulateDefaultSettings(_settings);
    }

    HdRenderSettingDescriptorList GetRenderSettingDescriptors() const override {
        return _settings;
    }

    // Supporting a type changes what Hydra hands over. Implicit surfaces would stop becoming
    // meshes, and ext computations would move skinned points out of the primvars.
    TfTokenVector const &GetSupportedRprimTypes() const override {
        static const TfTokenVector types = {
            HdPrimTypeTokens->mesh,        HdPrimTypeTokens->basisCurves,
            HdPrimTypeTokens->points,      HdPrimTypeTokens->nurbsCurves,
            HdPrimTypeTokens->nurbsPatch,  HdPrimTypeTokens->volume,
            HdPrimTypeTokens->tetMesh,
        };
        return types;
    }
    TfTokenVector const &GetSupportedSprimTypes() const override {
        static const TfTokenVector types = [] {
            TfTokenVector t = HdLightPrimTypeTokens();
            // Otherwise usdview's and usdrecord's camera light arrives as a UsdLux distantLight.
            t.erase(std::remove(t.begin(), t.end(), HdPrimTypeTokens->simpleLight), t.end());
            t.push_back(HdPrimTypeTokens->lightFilter);
            t.push_back(HdPrimTypeTokens->material);
            t.push_back(HdPrimTypeTokens->camera);
            return t;
        }();
        return types;
    }
    TfTokenVector const &GetSupportedBprimTypes() const override {
        static const TfTokenVector types = {HdPrimTypeTokens->renderBuffer};
        return types;
    }

    TfToken GetMaterialBindingPurpose() const override { return HdTokens->full; }

    HdResourceRegistrySharedPtr GetResourceRegistry() const override {
        return _resources;
    }

    VtDictionary GetRenderStats() const override {
        VtDictionary stats;
        pika_renderer *renderer = _pika.renderer();
        if (!renderer)
            return stats;
        pika_stat buffer[128];
        size_t count = 0;
        _pika.report(pika_stats(renderer, buffer, std::size(buffer), &count),
                     "reading the stats");
        for (size_t i = 0; i < count; ++i)
            stats[buffer[i].key] = VtValue(buffer[i].value);
        return stats;
    }

    HdAovDescriptor GetDefaultAovDescriptor(TfToken const &name) const override {
        if (name == HdAovTokens->color)
            return HdAovDescriptor(HdFormatFloat16Vec4, false,
                                   VtValue(GfVec4f(0.0f)));
        if (name == HdAovTokens->depth)
            return HdAovDescriptor(HdFormatFloat32, false, VtValue(1.0f));
        if (name == HdAovTokens->normal)
            return HdAovDescriptor(HdFormatFloat32Vec3, false,
                                   VtValue(GfVec3f(0.0f)));
        return HdAovDescriptor();
    }

    HdRenderPassSharedPtr CreateRenderPass(
        HdRenderIndex *index, HdRprimCollection const &collection) override {
        return std::make_shared<PikaRenderPass>(index, collection, _pika);
    }

    HdInstancer *CreateInstancer(HdSceneDelegate *delegate,
                                 SdfPath const &id) override {
        return new PikaInstancer(delegate, id, _pika);
    }
    void DestroyInstancer(HdInstancer *instancer) override { delete instancer; }

    HdRprim *CreateRprim(TfToken const &typeId, SdfPath const &id) override {
        if (typeId == HdPrimTypeTokens->mesh)
            return new PikaMesh(id, _pika);
        if (typeId == HdPrimTypeTokens->basisCurves)
            return new PikaCurves(id, _pika);
        return new PikaCountedRprim(typeId, id, _pika);
    }
    void DestroyRprim(HdRprim *rprim) override { delete rprim; }

    HdSprim *CreateSprim(TfToken const &typeId, SdfPath const &id) override {
        if (typeId == HdPrimTypeTokens->camera)
            return new HdCamera(id);
        if (typeId == HdPrimTypeTokens->material)
            return new PikaMaterial(id, _pika);
        if (typeId == HdPrimTypeTokens->distantLight || typeId == HdPrimTypeTokens->sphereLight ||
            typeId == HdPrimTypeTokens->rectLight || typeId == HdPrimTypeTokens->diskLight ||
            typeId == HdPrimTypeTokens->cylinderLight || typeId == HdPrimTypeTokens->domeLight)
            return new PikaLight(typeId, id, _pika);
        return new PikaCountedSprim(typeId, id, _pika);
    }
    HdSprim *CreateFallbackSprim(TfToken const &typeId) override {
        return CreateSprim(typeId, SdfPath::EmptyPath());
    }
    void DestroySprim(HdSprim *sprim) override { delete sprim; }

    HdBprim *CreateBprim(TfToken const &typeId, SdfPath const &id) override {
        if (typeId == HdPrimTypeTokens->renderBuffer)
            return new PikaRenderBuffer(id);
        return nullptr;
    }
    HdBprim *CreateFallbackBprim(TfToken const &typeId) override {
        return CreateBprim(typeId, SdfPath::EmptyPath());
    }
    void DestroyBprim(HdBprim *bprim) override { delete bprim; }

    void Update() override {
        if (pika_renderer *renderer = _pika.renderer())
            _pika.report(pika_sync_begin(renderer), "beginning a sync");
    }
    void CommitResources(HdChangeTracker *) override {
        if (pika_renderer *renderer = _pika.renderer())
            _pika.report(pika_sync_end(renderer), "ending a sync");
    }

private:
    Pika _pika;
    HdResourceRegistrySharedPtr _resources =
        std::make_shared<HdResourceRegistry>();
    HdRenderSettingDescriptorList _settings = {
        {"Texture cap (texels a side, 0 for none)", _tokens->textureCap, VtValue(0)},
        {"Shadow pool (MB)", _tokens->shadowPool, VtValue(256)},
        {"Sun threshold (dome light above it casts shadows, 0 for none)", _tokens->sunThreshold,
         VtValue(10.0f)},
        {"Occlusion distance (scene units, 0 for none)", _tokens->occlusionDistance,
         VtValue(1.5f)}};
};

} // namespace

class PikaRendererPlugin final : public HdRendererPlugin {
public:
    HdRenderDelegate *CreateRenderDelegate() override {
        return new PikaRenderDelegate();
    }
    HdRenderDelegate *CreateRenderDelegate(
        HdRenderSettingsMap const &settings) override {
        return new PikaRenderDelegate(settings);
    }
    void DeleteRenderDelegate(HdRenderDelegate *delegate) override {
        delete delegate;
    }
    // Pika brings its own Vulkan device, so the host's GPU setting doesn't apply.
#if PXR_VERSION >= 2611
    bool IsSupported(HdRendererCreateArgsSchema const &, std::string *) const override {
        return true;
    }
#else
    bool IsSupported(bool) const override { return true; }
#if PXR_VERSION >= 2605
    bool IsSupported(HdRendererCreateArgs const &, std::string *) const override { return true; }
#endif
#endif
};

TF_REGISTRY_FUNCTION(TfType) {
    HdRendererPluginRegistry::Define<PikaRendererPlugin>();
}

// Hosts on scene indices (Houdini 22's, husk on 21) get light links only through this. Without
// it, lightLink and categories arrive empty.
TF_REGISTRY_FUNCTION(HdSceneIndexPlugin) {
    VtArray<TfToken> lights;
    for (TfToken const &t : HdLightPrimTypeTokens())
        lights.push_back(t);
    using Tokens = HdRetainedTypedSampledDataSource<VtArray<TfToken>>;
    HdContainerDataSourceHandle const args = HdRetainedContainerDataSource::New(
        HdsiLightLinkingSceneIndexTokens->lightPrimTypes, Tokens::New(lights),
        HdsiLightLinkingSceneIndexTokens->lightFilterPrimTypes,
        Tokens::New({HdPrimTypeTokens->lightFilter}),
        HdsiLightLinkingSceneIndexTokens->geometryPrimTypes,
        Tokens::New({HdPrimTypeTokens->mesh}));
    HdSceneIndexPluginRegistry::GetInstance().RegisterSceneIndexForRenderer(
        "Pika",
        [](std::string const &, HdSceneIndexBaseRefPtr const &input,
           HdContainerDataSourceHandle const &args) {
            return HdsiLightLinkingSceneIndex::New(input, args);
        },
        args, 0, HdSceneIndexPluginRegistry::InsertionOrderAtEnd);
}

PXR_NAMESPACE_CLOSE_SCOPE
