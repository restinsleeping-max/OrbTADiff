$ErrorActionPreference = 'Stop'

$root = 'C:\Users\15387\projects\260512_TaDiff\260513_TADiff_demo'
$utf8 = [System.Text.UTF8Encoding]::new($false)

function Write-Utf8NoBom($path, $text) {
    [System.IO.File]::WriteAllText($path, $text, $utf8)
}

function Replace-Once($path, $old, $new) {
    $text = [System.IO.File]::ReadAllText($path)
    if (-not $text.Contains($old)) {
        throw "Pattern not found in $path"
    }
    $text = $text.Replace($old, $new)
    Write-Utf8NoBom $path $text
}

$apiH = Join-Path $root 'include\TA_Interface\TATerminalAPI.hpp'
Replace-Once $apiH @'
        // 输出设备：
        //   false:
        //      输出 tensor 保持在计算设备上。
        //
        //   true:
        //      返回前将输出 tensor 移动到 CPU。
        bool output_to_cpu = false;
'@ @'
        // 输出坐标系语义：
        //   "ref": fixed=ref, moving=tar_align_in_ref
        //   "tar": fixed=tar, moving=ref_align_in_tar
        //
        // 注意：C++ TA/Diff 核心不负责 ORB 或 affine warp；该字段只用于调用方
        // 标记传入 fixed/moving tensor 的业务语义。
        std::string output_coord = "ref";

        // 输出设备：
        //   false:
        //      输出 tensor 保持在计算设备上。
        //
        //   true:
        //      返回前将输出 tensor 移动到 CPU。
        bool output_to_cpu = false;
'@

Replace-Once $apiH @'
    // ============================================================
    // 离线阶段：
'@ @'
    // ============================================================
    // No-cache TA + Diff output.
    //
    // fixed/moving semantics:
    //   fixed_img_f32 is the image in the output coordinate system.
    //   moving_align_img_f32 is the other image already coarse-aligned
    //   into the fixed coordinate system by the caller.
    //
    // tar->ref:
    //   fixed = ref
    //   moving_align = tar_align_in_ref
    //
    // ref->tar:
    //   fixed = tar
    //   moving_align = ref_align_in_tar
    // ============================================================

    struct TADiffOutput {
        bool success = false;
        std::string message;
        std::string output_coord = "ref";

        // [N, 4], x0,y0,x1,y1
        torch::Tensor coords;

        // [N, 2], tx,ty. Semantics: translate moving patch onto fixed patch.
        torch::Tensor txty;

        // [1, 1, H, W], float32. Lives in fixed coordinate system.
        torch::Tensor diff_record;

        // debug optional
        torch::Tensor debug_best_idx;
        torch::Tensor debug_best_score;
        torch::Tensor debug_peak_gap;
        torch::Tensor debug_valid_mask;
        torch::Tensor debug_score_map;

        TAAlignTiming timing;
    };


    // ============================================================
    // No-cache online stage:
    // Run local TA and build full-image diff_record from fixed/moving tensors.
    //
    // This function does not execute:
    //   - ORB / ECC / affine warp
    //   - cv::Mat conversion
    //   - disk IO
    //   - ref cache load/save
    // ============================================================

    TADiffOutput diffTATerminalNoCache(
        const torch::Tensor& fixed_img_f32,
        const torch::Tensor& fixed_mask_f32,
        const torch::Tensor& moving_align_img_f32,
        const torch::Tensor& moving_align_mask_f32,
        const TAAlignConfig& config
    );


    // ============================================================
    // 离线阶段：
'@

$diffH = Join-Path $root 'include\TA_Core\TADiffRecord.hpp'
Write-Utf8NoBom $diffH @'
#pragma once

#include <torch/torch.h>

#include "TA_Interface/TATerminalAPI.hpp"

namespace ta {

    torch::Tensor buildTADiffRecordFromTranslations(
        const torch::Tensor& fixed_img_f32,
        const torch::Tensor& fixed_mask_f32,
        const torch::Tensor& moving_align_img_f32,
        const torch::Tensor& moving_align_mask_f32,
        const torch::Tensor& coords,
        const torch::Tensor& txty,
        int patch_size
    );

    TADiffOutput runTADiffNoCacheCore(
        const torch::Tensor& fixed_img_f32,
        const torch::Tensor& fixed_mask_f32,
        const torch::Tensor& moving_align_img_f32,
        const torch::Tensor& moving_align_mask_f32,
        const TAAlignConfig& config
    );

} // namespace ta
'@

$diffCpp = Join-Path $root 'src\TA_Core\TADiffRecord.cpp'
Write-Utf8NoBom $diffCpp @'
#include "TA_Core/TADiffRecord.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>

#include "TA_Core/TAPatchTranslationTensor.hpp"
#include "TA_Core/TAPatchUtils.hpp"
#include "TA_Core/TAPreprocess.hpp"

namespace ta {

    namespace idx = torch::indexing;

    namespace {

        double nowMs() {
            using clock = std::chrono::high_resolution_clock;
            static const auto t0 = clock::now();
            const auto t = clock::now();
            return std::chrono::duration<double, std::milli>(t - t0).count();
        }

        void syncIfCuda(const torch::Device& device) {
            if (device.is_cuda()) {
                torch::cuda::synchronize(device.index());
            }
        }

        TAPatchTranslationConfig makePatchTranslationConfig(const TAAlignConfig& config) {
            TAPatchTranslationConfig pt_config;
            pt_config.edge_width = config.edge_width;
            pt_config.min_nonzero_pixels = config.min_nonzero_pixels;
            pt_config.is_debug = config.is_debug;
            return pt_config;
        }

        torch::Tensor moveOutputTensorByConfig(
            const torch::Tensor& t,
            const torch::Device& target_device,
            const TAAlignConfig& config
        ) {
            if (!t.defined()) {
                return t;
            }
            if (config.output_to_cpu) {
                return t.to(torch::kCPU).contiguous();
            }
            return t.to(target_device).contiguous();
        }

        void validateImage4D(const torch::Tensor& t, const char* name) {
            if (!t.defined()) {
                throw std::invalid_argument(std::string(name) + " undefined.");
            }
            if (t.scalar_type() != torch::kFloat32) {
                throw std::invalid_argument(std::string(name) + " must be float32.");
            }
            if (t.dim() != 4 || t.size(0) != 1 || t.size(1) != 1) {
                throw std::invalid_argument(std::string(name) + " must be [1,1,H,W].");
            }
            if (t.size(2) <= 0 || t.size(3) <= 0) {
                throw std::invalid_argument(std::string(name) + " has invalid H/W.");
            }
        }

        void translationSlices(
            int64_t patch_size,
            int64_t tx,
            int64_t ty,
            int64_t& src_x0,
            int64_t& src_x1,
            int64_t& dst_x0,
            int64_t& dst_x1,
            int64_t& src_y0,
            int64_t& src_y1,
            int64_t& dst_y0,
            int64_t& dst_y1
        ) {
            src_x0 = std::max<int64_t>(0, -tx);
            src_x1 = std::min<int64_t>(patch_size, patch_size - tx);
            dst_x0 = std::max<int64_t>(0, tx);
            dst_x1 = std::min<int64_t>(patch_size, patch_size + tx);

            src_y0 = std::max<int64_t>(0, -ty);
            src_y1 = std::min<int64_t>(patch_size, patch_size - ty);
            dst_y0 = std::max<int64_t>(0, ty);
            dst_y1 = std::min<int64_t>(patch_size, patch_size + ty);
        }

    } // anonymous namespace


    torch::Tensor buildTADiffRecordFromTranslations(
        const torch::Tensor& fixed_img_f32,
        const torch::Tensor& fixed_mask_f32,
        const torch::Tensor& moving_align_img_f32,
        const torch::Tensor& moving_align_mask_f32,
        const torch::Tensor& coords,
        const torch::Tensor& txty,
        int patch_size
    ) {
        validateImage4D(fixed_img_f32, "fixed_img_f32");
        validateImage4D(fixed_mask_f32, "fixed_mask_f32");
        validateImage4D(moving_align_img_f32, "moving_align_img_f32");
        validateImage4D(moving_align_mask_f32, "moving_align_mask_f32");

        if (fixed_img_f32.sizes() != moving_align_img_f32.sizes() ||
            fixed_img_f32.sizes() != fixed_mask_f32.sizes() ||
            fixed_img_f32.sizes() != moving_align_mask_f32.sizes()) {
            throw std::invalid_argument("fixed/moving image/mask shapes must match.");
        }

        if (fixed_img_f32.device() != moving_align_img_f32.device() ||
            fixed_img_f32.device() != fixed_mask_f32.device() ||
            fixed_img_f32.device() != moving_align_mask_f32.device()) {
            throw std::invalid_argument("fixed/moving image/mask devices must match.");
        }

        if (!coords.defined() || coords.dim() != 2 || coords.size(1) != 4) {
            throw std::invalid_argument("coords must be [N,4].");
        }
        if (!txty.defined() || txty.dim() != 2 || txty.size(1) != 2) {
            throw std::invalid_argument("txty must be [N,2].");
        }
        if (coords.size(0) != txty.size(0)) {
            throw std::invalid_argument("coords and txty N mismatch.");
        }

        const int64_t N = coords.size(0);
        torch::Tensor coords_cpu = coords.to(torch::kCPU).to(torch::kInt64).contiguous();
        torch::Tensor txty_cpu = txty.to(torch::kCPU).to(torch::kInt64).contiguous();

        torch::Tensor diff_record = torch::zeros_like(fixed_img_f32);
        torch::Tensor fixed_mask_bool = fixed_mask_f32.gt(0.0f);
        torch::Tensor moving_mask_bool = moving_align_mask_f32.gt(0.0f);

        for (int64_t i = 0; i < N; ++i) {
            const int64_t x0 = coords_cpu.index({ i, 0 }).item<int64_t>();
            const int64_t y0 = coords_cpu.index({ i, 1 }).item<int64_t>();
            const int64_t tx = txty_cpu.index({ i, 0 }).item<int64_t>();
            const int64_t ty = txty_cpu.index({ i, 1 }).item<int64_t>();

            int64_t src_x0 = 0;
            int64_t src_x1 = 0;
            int64_t dst_x0 = 0;
            int64_t dst_x1 = 0;
            int64_t src_y0 = 0;
            int64_t src_y1 = 0;
            int64_t dst_y0 = 0;
            int64_t dst_y1 = 0;

            translationSlices(
                patch_size,
                tx,
                ty,
                src_x0,
                src_x1,
                dst_x0,
                dst_x1,
                src_y0,
                src_y1,
                dst_y0,
                dst_y1
            );

            if (src_x1 <= src_x0 || src_y1 <= src_y0 ||
                dst_x1 <= dst_x0 || dst_y1 <= dst_y0) {
                continue;
            }

            torch::Tensor fixed_sub = fixed_img_f32.index({
                idx::Slice(), idx::Slice(),
                idx::Slice(y0 + dst_y0, y0 + dst_y1),
                idx::Slice(x0 + dst_x0, x0 + dst_x1)
            });

            torch::Tensor moving_sub = moving_align_img_f32.index({
                idx::Slice(), idx::Slice(),
                idx::Slice(y0 + src_y0, y0 + src_y1),
                idx::Slice(x0 + src_x0, x0 + src_x1)
            });

            torch::Tensor fixed_mask_sub = fixed_mask_bool.index({
                idx::Slice(), idx::Slice(),
                idx::Slice(y0 + dst_y0, y0 + dst_y1),
                idx::Slice(x0 + dst_x0, x0 + dst_x1)
            });

            torch::Tensor moving_mask_sub = moving_mask_bool.index({
                idx::Slice(), idx::Slice(),
                idx::Slice(y0 + src_y0, y0 + src_y1),
                idx::Slice(x0 + src_x0, x0 + src_x1)
            });

            torch::Tensor valid_mask = fixed_mask_sub.logical_and(moving_mask_sub).contiguous();

            if (!valid_mask.any().item<bool>()) {
                continue;
            }

            torch::Tensor diff_sub = (fixed_sub - moving_sub).abs();
            torch::Tensor roi_sub = diff_record.index({
                idx::Slice(), idx::Slice(),
                idx::Slice(y0 + dst_y0, y0 + dst_y1),
                idx::Slice(x0 + dst_x0, x0 + dst_x1)
            });

            torch::Tensor merged = torch::maximum(roi_sub, diff_sub);
            roi_sub.index_put_({ valid_mask }, merged.index({ valid_mask }));
        }

        return diff_record.contiguous();
    }


    TADiffOutput runTADiffNoCacheCore(
        const torch::Tensor& fixed_img_f32,
        const torch::Tensor& fixed_mask_f32,
        const torch::Tensor& moving_align_img_f32,
        const torch::Tensor& moving_align_mask_f32,
        const TAAlignConfig& config
    ) {
        TADiffOutput output;
        output.output_coord = config.output_coord;

        try {
            const torch::Device device = fixed_img_f32.device();
            const int H = static_cast<int>(fixed_img_f32.size(2));
            const int W = static_cast<int>(fixed_img_f32.size(3));

            syncIfCuda(device);
            const double t_total0 = nowMs();

            syncIfCuda(device);
            const double t_pre0 = nowMs();
            torch::Tensor fixed_pre_f32 = preprocessTAImageTensor(fixed_img_f32, fixed_mask_f32, config);
            torch::Tensor moving_pre_f32 = preprocessTAImageTensor(moving_align_img_f32, moving_align_mask_f32, config);
            syncIfCuda(device);
            const double t_pre1 = nowMs();
            output.timing.ct_preprocess_ms = t_pre1 - t_pre0;

            syncIfCuda(device);
            const double t_patch0 = nowMs();
            torch::Tensor coords_cpu = computeTAPatchCoordsCPU(H, W, config.patch_size, config.overlap);
            torch::Tensor coords = coords_cpu.to(device).contiguous();
            torch::Tensor fixed_patches = extractTAPatchesByCoords(fixed_pre_f32, coords, config.patch_size);
            torch::Tensor moving_patches = extractTAPatchesByCoords(moving_pre_f32, coords, config.patch_size);
            syncIfCuda(device);
            const double t_patch1 = nowMs();
            output.timing.ct_patch_extract_ms = t_patch1 - t_patch0;

            syncIfCuda(device);
            const double t_align0 = nowMs();
            TAPatchTranslationConfig pt_config = makePatchTranslationConfig(config);
            TAPatchTranslationBatchResult ta_result = alignTAPatchesFFTTotalMaskTensor(
                moving_patches,
                fixed_patches,
                pt_config
            );
            syncIfCuda(device);
            const double t_align1 = nowMs();
            output.timing.ct_translation_ms = t_align1 - t_align0;

            torch::Tensor txty_on_device = ta_result.txty_tensor.to(device).contiguous();

            syncIfCuda(device);
            const double t_diff0 = nowMs();
            torch::Tensor diff_record = buildTADiffRecordFromTranslations(
                fixed_img_f32,
                fixed_mask_f32,
                moving_align_img_f32,
                moving_align_mask_f32,
                coords,
                txty_on_device,
                config.patch_size
            );
            syncIfCuda(device);
            const double t_diff1 = nowMs();
            output.timing.ct_build_output_ms = t_diff1 - t_diff0;

            syncIfCuda(device);
            const double t_total1 = nowMs();
            output.timing.ct_total_ms = t_total1 - t_total0;

            output.coords = moveOutputTensorByConfig(coords, device, config);
            output.txty = moveOutputTensorByConfig(ta_result.txty_tensor, device, config);
            output.diff_record = moveOutputTensorByConfig(diff_record, device, config);
            output.debug_best_idx = moveOutputTensorByConfig(ta_result.best_idx, device, config);
            output.debug_best_score = moveOutputTensorByConfig(ta_result.best_score, device, config);
            output.debug_peak_gap = moveOutputTensorByConfig(ta_result.peak_gap, device, config);
            output.debug_valid_mask = moveOutputTensorByConfig(ta_result.valid_mask, device, config);
            output.debug_score_map = moveOutputTensorByConfig(ta_result.debug_score_map, device, config);

            output.success = true;
            output.message = "OK";
            return output;
        }
        catch (const c10::Error& e) {
            output.success = false;
            output.message = std::string("runTADiffNoCacheCore caught c10::Error: ") + e.what_without_backtrace();
            return output;
        }
        catch (const std::exception& e) {
            output.success = false;
            output.message = std::string("runTADiffNoCacheCore caught exception: ") + e.what();
            return output;
        }
    }

} // namespace ta
'@

$apiCpp = Join-Path $root 'src\TA_Interface\TATerminalAPI.cpp'
Replace-Once $apiCpp @'
#include "TA_Core/TATensorCheck.hpp"
#include "TA_Core/TATranslationAlign.hpp"
namespace ta {
'@ @'
#include "TA_Core/TATensorCheck.hpp"
#include "TA_Core/TATranslationAlign.hpp"
#include "TA_Core/TADiffRecord.hpp"
namespace ta {
'@

Replace-Once $apiCpp @'

} // namespace ta
'@ @'

    TADiffOutput diffTATerminalNoCache(
        const torch::Tensor& fixed_img_f32,
        const torch::Tensor& fixed_mask_f32,
        const torch::Tensor& moving_align_img_f32,
        const torch::Tensor& moving_align_mask_f32,
        const TAAlignConfig& config
    ) {
        TADiffOutput output;
        output.output_coord = config.output_coord;

        std::string error;
        if (!checkImageTensor4D1CHFloat(fixed_img_f32, "fixed_img_f32", error) ||
            !checkMaskTensor4D1CHFloat(fixed_mask_f32, "fixed_mask_f32", error) ||
            !checkImageTensor4D1CHFloat(moving_align_img_f32, "moving_align_img_f32", error) ||
            !checkMaskTensor4D1CHFloat(moving_align_mask_f32, "moving_align_mask_f32", error)) {
            output.success = false;
            output.message = error;
            return output;
        }

        if (!checkSameTensorShape(fixed_img_f32, fixed_mask_f32, "fixed_img_f32", "fixed_mask_f32", error) ||
            !checkSameTensorShape(fixed_img_f32, moving_align_img_f32, "fixed_img_f32", "moving_align_img_f32", error) ||
            !checkSameTensorShape(fixed_img_f32, moving_align_mask_f32, "fixed_img_f32", "moving_align_mask_f32", error)) {
            output.success = false;
            output.message = error;
            return output;
        }

        if (!checkSameTensorDevice(fixed_img_f32, fixed_mask_f32, "fixed_img_f32", "fixed_mask_f32", error) ||
            !checkSameTensorDevice(fixed_img_f32, moving_align_img_f32, "fixed_img_f32", "moving_align_img_f32", error) ||
            !checkSameTensorDevice(fixed_img_f32, moving_align_mask_f32, "fixed_img_f32", "moving_align_mask_f32", error)) {
            output.success = false;
            output.message = error;
            return output;
        }

        if (config.output_coord != "ref" && config.output_coord != "tar") {
            output.success = false;
            output.message = "config.output_coord must be ref or tar.";
            return output;
        }

        return runTADiffNoCacheCore(
            fixed_img_f32,
            fixed_mask_f32,
            moving_align_img_f32,
            moving_align_mask_f32,
            config
        );
    }

} // namespace ta
'@

$taCpp = Join-Path $root 'src\TA_Core\TATranslationAlign.cpp'
Replace-Once $taCpp 'config.output_mode == "aligned_tar_pathces"' 'config.output_mode == "aligned_tar_patches"'

Write-Host 'Applied no-cache TA+diff branch patch.'
