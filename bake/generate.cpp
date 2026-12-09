#include <MaterialXCore/Document.h>
#include <MaterialXFormat/Util.h>
#include <MaterialXFormat/XmlIo.h>
#include <MaterialXGenHw/HwConstants.h>
#include <MaterialXGenHw/HwShaderGenerator.h>
#include <MaterialXGenHw/Nodes/HwSurfaceNode.h>
#include <MaterialXGenShader/GenContext.h>
#include <MaterialXGenShader/Shader.h>
#include <MaterialXGenSlang/SlangShaderGenerator.h>

#include <algorithm>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <set>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/stat.h>

namespace mx = MaterialX;

namespace {

const std::string materialx = MATERIALX;
const std::string bake = BAKE;

void write(std::string const &path, std::string const &text) {
    std::ofstream file(path);
    file << text;
    if (!file)
        throw std::runtime_error("cannot write " + path);
}

std::string lines(mx::VariableBlock const &block, std::string const &kind) {
    std::string text;
    for (size_t i = 0; i < block.size(); ++i) {
        mx::ShaderPort const *port = block[i];
        if (port->getType() == mx::Type::FILENAME) {
            text += "texture " + port->getVariable() + "\n";
            continue;
        }
        text += kind + " " + port->getType().getName() + " " + port->getVariable();
        if (port->getValue())
            text += " " + port->getValue()->getValueString();
        text += "\n";
    }
    return text;
}

// What the pixel stage reads of each vertex, set from a Vertex p.
std::string fields(mx::ShaderStage const &stage) {
    std::string text = "    o.SV_Position = p.position;\n";
    mx::VariableBlock const &block = stage.getInputBlock(mx::HW::VERTEX_DATA);
    std::set<std::string> primvars;
    for (size_t i = 0; i < block.size(); ++i) {
        mx::ShaderPort const *port = block[i];
        std::string const &name = port->getVariable();
        std::string value;
        if (name == "positionWorld")
            value = "p.world";
        else if (name == "normalWorld")
            value = "p.normal";
        else if (name == "tangentWorld")
            value = "p.tangent";
        else if (name == "bitangentWorld")
            value = "p.bitangent";
        else if (name == "link")
            value = "asint(p.link)";
        else if (name == "texcoord_0" && port->getType() == mx::Type::VECTOR2) {
            value = "p.texcoord";
            primvars.insert("st");
        } else if (name.rfind("i_geomprop_", 0) == 0 && port->getType() == mx::Type::VECTOR2) {
            value = "p.texcoord";
            primvars.insert(name.substr(std::string("i_geomprop_").size()));
        } else
            throw std::runtime_error("the surface reads " + name + " as a " +
                                     port->getType().getName() +
                                     ", which Pika's vertex stage does not provide (of the "
                                     "primvars, it provides one float2: the texcoord, UV0 or "
                                     "a float2 geomprop)");
        text += "    o." + name + " = " + value + ";\n";
    }
    if (primvars.size() > 1) {
        std::string names;
        for (std::string const &primvar : primvars)
            names += (names.empty() ? "" : " and ") + primvar;
        throw std::runtime_error("the surface reads the primvars " + names +
                                 " (UV0, the texcoord its nodes read by default, is st), and a "
                                 "mesh is drawn with one texcoord");
    }
    return text;
}

std::string surface(std::string const &fields) {
    return "// Written by bake/generate.cpp: the surface as a view draws it.\n\n"
           "#include \"frame.slang\"\n#include \"pixel.slang\"\n\n"
           "[shader(\"vertex\")]\n"
           "VertexData vs(uint vertex : SV_VulkanVertexID, uint slot : SV_VulkanInstanceID)\n"
           "{\n    Vertex p = drawn(vertex, slot);\n    VertexData o;\n" +
           fields +
           "    return o;\n}\n\n"
           "[shader(\"fragment\")]\n"
           "float4 fs(VertexData v) : SV_Target\n{\n    return fragmentMain(v);\n}\n";
}

// The surface's diffuse albedo is what a unit sky adds to its emission.
std::string capture(std::string const &fields) {
    return "// Written by bake/generate.cpp: the surface as the bake's capture sees it, in a furnace.\n\n"
           "#include \"furnace.slang\"\n#include \"pixel.slang\"\n\n"
           "struct Captured\n{\n    VertexData data;\n    float3 position : SURFEL_POSITION;\n"
           "    nointerpolation uint mesh : SURFEL_MESH;\n};\n\n"
           "[shader(\"vertex\")]\n"
           "Captured vs(uint vertex : SV_VulkanVertexID, uint instance : SV_VulkanInstanceID)\n"
           "{\n    Vertex p = captured(vertex, instance);\n    VertexData o;\n" +
           fields +
           "    return Captured(o, p.world, capture->meshes[instance]);\n}\n\n"
           "[shader(\"fragment\")]\n"
           "void fs(Captured c)\n{\n    sky = 1;\n    float3 lit = fragmentMain(c.data).rgb;\n"
           "    sky = 0;\n    float3 emission = fragmentMain(c.data).rgb;\n"
           "    append(c.position, c.mesh, lit - emission, emission);\n}\n";
}

class Surface : public mx::HwSurfaceNode {
  public:
    static mx::ShaderNodeImplPtr create() { return std::make_shared<Surface>(); }

    void createVariables(mx::ShaderNode const &node, mx::GenContext &context,
                         mx::Shader &shader) const override {
        mx::HwSurfaceNode::createVariables(node, context, shader);
        if (bsdf(node))
            mx::addStageInput(mx::HW::VERTEX_DATA, mx::Type::INTEGER, "link",
                              shader.getStage(mx::Stage::PIXEL));
    }

    void emitLightLoop(mx::ShaderNode const &node, mx::GenContext &context, mx::ShaderStage &stage,
                       std::string const &color) const override {
        mx::ShaderNode const *bsdf = this->bsdf(node);
        if (!bsdf)
            return;
        auto const &g = static_cast<mx::HwShaderGenerator const &>(context.getShaderGenerator());
        // N, V, P, L and occlusion are HwSurfaceNode's, declared before the loop.
        g.emitComment("Pika's light loop (bake/generate.cpp)", stage);
        std::string const &vd = stage.getInputBlock(mx::HW::VERTEX_DATA).getInstance();
        g.emitLine("load_surface(P)", stage);
        g.emitLine("Lights lights = lights_at(P, " + vd + ".link)", stage);
        g.emitLine("Light light", stage);
        g.emitLine("while (lights.next(light))", stage, false);
        g.emitScopeBegin(stage);
        g.emitLine("Incident incident = incident_light(light, P, N)", stage);
        g.emitLine("L = incident.direction", stage);
        g.emitLine("occlusion = visibility(light, P)", stage);
        if (bsdf->hasClassification(mx::ShaderNode::Classification::BSDF_R)) {
            g.emitLine("ClosureData closureData = makeClosureData(CLOSURE_TYPE_REFLECTION, L, V, "
                       "N, P, occlusion)",
                       stage);
            g.emitFunctionCall(*bsdf, context, stage);
        } else {
            g.emitLineBegin(stage);
            g.emitOutput(bsdf->getOutput(), true, true, context, stage);
            g.emitLineEnd(stage);
        }
        g.emitLine(color + " += incident.illuminance * " + bsdf->getOutput()->getVariable() +
                       ".response",
                   stage);
        g.emitScopeEnd(stage);
        g.emitLine("occlusion = 1.0", stage);
        g.emitLineBreak(stage);
    }

  private:
    mx::ShaderNode const *bsdf(mx::ShaderNode const &node) const {
        mx::ShaderInput const *input = node.getInput(getBsdfInputName());
        return input ? input->getConnectedSibling() : nullptr;
    }
};

class Generator : public mx::SlangShaderGenerator {
  public:
    Generator() : mx::SlangShaderGenerator(mx::TypeSystem::create()) {
        registerImplementation("IM_surface_" + mx::SlangShaderGenerator::TARGET, Surface::create);
    }

  protected:
    void emitUniforms(mx::GenContext &context, mx::ShaderStage &stage,
                      bool lighting) const override {
        if (stage.getName() != mx::Stage::PIXEL)
            return mx::SlangShaderGenerator::emitUniforms(context, stage, lighting);
        // A private uniform is still its token here ($time), not its name (u_time).
        mx::VariableBlock const &priv = stage.getUniformBlock(mx::HW::PRIVATE_UNIFORMS);
        for (size_t i = 0; i < priv.size(); ++i) {
            std::string const &token = priv[i]->getVariable();
            if (token == mx::HW::T_VIEW_POSITION)
                continue;
            auto const named = _tokenSubstitutions.find(token);
            std::string const name = named == _tokenSubstitutions.end() ? token : named->second;
            throw std::runtime_error("the surface reads " + name +
                                     ", which Pika's view does not provide");
        }
        emitLine("cbuffer " + stage.getName() + "CB", stage, false);
        emitScopeBegin(stage);
        emitVariableDeclarations(stage.getUniformBlock(mx::HW::PUBLIC_UNIFORMS),
                                 _syntax->getUniformQualifier(), mx::Syntax::SEMICOLON, context,
                                 stage);
        emitScopeEnd(stage);
        emitLineBreak(stage);
    }
};

void generate(std::string const &path, std::string const &out) {
    mx::DocumentPtr libraries = mx::createDocument();
    mx::loadLibraries({"libraries"}, mx::FileSearchPath(materialx), libraries);
    for (char const *name : {"IM_normalmap_float_genglsl", "IM_normalmap_vector2_genglsl"}) {
        mx::ImplementationPtr impl = libraries->getImplementation(name);
        if (!impl)
            throw std::runtime_error(std::string("the MaterialX libraries have no ") + name);
        impl->setFile(bake + "/libraries/stdlib/genglsl/mx_normalmap.glsl");
    }
    mx::DocumentPtr doc = mx::createDocument();
    mx::readFromXmlFile(doc, path);
    doc->importLibrary(libraries);
    for (mx::NodePtr const &node : doc->getNodes()) {
        if (!node->getNodeDef())
            throw std::runtime_error("node " + node->getName() + " names the nodedef " +
                                     node->getNodeDefString() +
                                     ", which the MaterialX libraries do not define");
    }
    mx::NodePtr material = doc->getNode("material");
    if (!material)
        throw std::runtime_error("the document has no node named material");

    mx::ShaderGeneratorPtr generator = std::make_shared<Generator>();
    mx::GenContext context(generator);
    // A library file under bake/ shadows MaterialX's of the same path.
    context.registerSourceCodeSearchPath(mx::FilePath(bake));
    context.registerSourceCodeSearchPath(mx::FilePath(materialx));
    mx::GenOptions &options = context.getOptions();
    options.hwSpecularEnvironmentMethod = mx::SPECULAR_ENVIRONMENT_NONE;
    options.hwMaxActiveLightSources = 0;
    options.hwImplicitBitangents = true;
    mx::ShaderPtr shader = generator->generate("pika", material, context);

    std::string pixel = "static const bool u_refractionTwoSided = false;\n" +
                        shader->getSourceCode(mx::Stage::PIXEL);
    // A plain function, which the entries in surface.slang and capture.slang call.
    std::string const entry = "[shader(\"fragment\")]\nfloat4 fragmentMain(VertexData _vd) : SV_Target\n";
    size_t const at = pixel.find(entry);
    if (at == std::string::npos || pixel.find(entry, at + 1) != std::string::npos)
        throw std::runtime_error("the pixel stage has no single fragmentMain entry to call");
    pixel.replace(at, entry.size(), "float4 fragmentMain(VertexData _vd)\n");
    mx::ShaderStage const &stage = shader->getStage(mx::Stage::PIXEL);
    std::string manifest = "materialx " + mx::getVersionString() + "\n" +
                           lines(stage.getUniformBlock(mx::HW::PUBLIC_UNIFORMS), "uniform");
    write(out + "/pixel.slang", pixel);
    std::string const read = fields(stage);
    write(out + "/surface.slang", surface(read));
    write(out + "/capture.slang", capture(read));
    write(out + "/manifest", manifest);
}

void libraries() {
    std::filesystem::path root = materialx + "/libraries";
    std::vector<std::string> lines;
    for (auto const &entry : std::filesystem::recursive_directory_iterator(root)) {
        if (!entry.is_regular_file())
            continue;
        // std::filesystem's clock has its own epoch before C++20.
        struct stat status;
        if (stat(entry.path().c_str(), &status) != 0)
            throw std::runtime_error("cannot stat " + entry.path().string());
        lines.push_back(entry.path().lexically_relative(root).string() + " " +
                        std::to_string(status.st_size) + " " + std::to_string(status.st_mtime));
    }
    std::sort(lines.begin(), lines.end());
    std::string text = "materialx " + mx::getVersionString() + "\n";
    for (std::string const &line : lines)
        text += line + "\n";
    fputs(text.c_str(), stdout);
}

} // namespace

int main(int argc, char **argv) {
    std::string job = argc > 1 ? argv[1] : "";
    try {
        if (job == "libraries" && argc == 2) {
            libraries();
        } else if (argc == 3 && job != "libraries") {
            generate(argv[1], argv[2]);
        } else {
            fprintf(stderr, "usage: generate <document.mtlx> <out>\n"
                            "       generate libraries\n");
            return 2;
        }
    } catch (std::exception const &e) {
        fprintf(stderr, "generate: error: %s\n", e.what());
        return 1;
    }
    return 0;
}
