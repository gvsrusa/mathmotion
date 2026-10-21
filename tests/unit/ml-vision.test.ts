import { describe, expect, it } from "vitest";
import {
  ARCHS, ARCH_PARAMS, ARCH_RF, DEGRADATION, GRIDS, KERNELS, STACKS, changedFraction, convGrid, convTerms, luma, permutation, poolGrid,
  renderScene, resizeKernel, rfMaps, shiftGrid, shufflePixels, stackVsBig, toGrey,
} from "@/lib/ml/vision";
import { receptiveFields } from "@/lib/ml/cnn";

describe("pictures", () => {
  it("scenes are deterministic RGB arrays of the right size", () => {
    const a = renderScene("sunset", 48);
    expect(a.d.length).toBe(48 * 48 * 3);
    expect(Array.from(renderScene("sunset", 48).d)).toEqual(Array.from(a.d));
    // Dot's head is orange
    const dot = renderScene("dot", 48);
    const i = (Math.floor(0.27 * 48) * 48 + 24) * 3;
    expect(dot.d[i]).toBeGreaterThan(200);
    expect(dot.d[i + 2]).toBeLessThan(40);
  });
  it("luma and grey", () => {
    expect(luma(255, 255, 255)).toBeCloseTo(255);
    expect(luma(255, 0, 0)).toBeCloseTo(76.245);
    expect(toGrey(renderScene("apple", 8)).every((v) => v >= 0 && v <= 1)).toBe(true);
  });
  it("shuffling is a permutation: same multiset of numbers", () => {
    const img = renderScene("apple", 16);
    const p = permutation(256);
    expect(new Set(p).size).toBe(256);
    const s = shufflePixels(img, p);
    expect(Array.from(s.d).sort((x, y) => x - y)).toEqual(Array.from(img.d).sort((x, y) => x - y));
    expect(Array.from(s.d)).not.toEqual(Array.from(img.d));
  });
});

describe("kernels", () => {
  it("presets: blur sums to 1, edge detectors sum to 0", () => {
    const sum = (k: number[][]) => k.flat().reduce((a, b) => a + b, 0);
    expect(sum(KERNELS.blur.k)).toBeCloseTo(1);
    expect(sum(KERNELS.gauss.k)).toBeCloseTo(1);
    expect(sum(KERNELS.sharpen.k)).toBe(1);
    expect(sum(KERNELS.edges.k)).toBe(0);
    expect(sum(KERNELS.vertical.k)).toBe(0);
    expect(resizeKernel(KERNELS.identity.k, 5)[2][2]).toBe(1);
    expect(resizeKernel(KERNELS.identity.k, 1)).toEqual([[1]]);
  });
  it("convGrid sizes, padding, stride, bias, ReLU", () => {
    const img = GRIDS.plus.img;
    expect(convGrid(img, KERNELS.identity.k).length).toBe(6);
    expect(convGrid(img, KERNELS.identity.k, 1, 1)).toEqual(img);
    expect(convGrid(img, KERNELS.identity.k, 2, 1).length).toBe(4);
    expect(convGrid(img, KERNELS.identity.k, 3, 0).length).toBe(2);
    const e = convGrid(img, KERNELS.edges.k, 1, 1, 0, true);
    expect(Math.min(...e.flat())).toBe(0);
    expect(convGrid([[1]], [[2]], 1, 0, 0.5)).toEqual([[2.5]]);
    const t = convTerms(img, KERNELS.edges.k, 1, 1, 0, 0);
    expect(t.filter((q) => q.pad).length).toBe(5);
    const total = t.reduce((s, q) => s + q.v * q.w, 0);
    expect(total).toBeCloseTo(convGrid(img, KERNELS.edges.k, 1, 1)[0][0]);
  });
});

describe("receptive fields and pooling", () => {
  it("rfMaps marks exactly the receptive field and counts paths", () => {
    const L = STACKS.two.layers;
    const maps = rfMaps(L, 9, 2, 2, 2);
    const nz = Array.from(maps[0]).filter((v) => v > 0).length;
    expect(nz).toBe(25); // 5×5
    expect(Math.max(...maps[0])).toBe(9); // centre: 3×3 paths
    expect(Array.from(maps[0]).reduce((a, b) => a + b, 0)).toBe(81);
    const tv = STACKS.tinyvgg.layers;
    const rf = receptiveFields(tv, 28);
    const m = rfMaps(tv, 28, 6, 1, 1);
    expect(Array.from(m[0]).filter((v) => v > 0).length).toBe(rf[6].r ** 2);
    const dil = rfMaps(STACKS.dilated.layers, 32, 3, 16, 16);
    expect(Array.from(dil[0]).filter((v) => v > 0).length).toBe(receptiveFields(STACKS.dilated.layers, 32)[3].r ** 2);
  });
  it("pooling and shift", () => {
    const g = [[1, 2, 0, 0], [3, 4, 0, 1], [0, 0, 5, 0], [0, 0, 0, 6]];
    expect(poolGrid(g)).toEqual([[4, 1], [0, 6]]);
    expect(poolGrid(g, 2, 2, "avg")).toEqual([[2.5, 0.25], [0, 2.75]]);
    expect(poolGrid(g, 3, 1).length).toBe(2);
    expect(shiftGrid(g, 1, 0)[0]).toEqual([0, 1, 2, 0]);
    expect(changedFraction(g, g)).toBe(0);
    expect(changedFraction(g, shiftGrid(g, 1, 0))).toBeGreaterThan(0.4);
  });
});

describe("architectures", () => {
  it("parameter counts computed from the published layer tables", () => {
    expect(ARCH_PARAMS.lenet).toBe(61706);
    expect(ARCH_PARAMS.alexnet).toBe(60965224);
    expect(ARCH_PARAMS.vgg16).toBe(138357544);
    // torchvision's reference counts
    expect(ARCH_PARAMS.resnet18).toBe(11689512);
    expect(ARCH_PARAMS.resnet34).toBe(21797672);
    expect(ARCH_PARAMS.resnet50).toBe(25557032);
    expect(ARCH_PARAMS.resnet152).toBe(60192808);
    expect(ARCH_PARAMS.googlenet).toBeGreaterThan(6.5e6);
    expect(ARCH_PARAMS.googlenet).toBeLessThan(7.2e6);
  });
  it("receptive fields of the last layer", () => {
    expect(ARCH_RF.alexnet).toBe(195);
    expect(ARCH_RF.vgg16).toBe(212);
  });
  it("timeline data is ordered and errors fall", () => {
    const im = ARCHS.filter((a) => a.top5 !== null);
    for (let i = 1; i < im.length; i++) expect(im[i].year).toBeGreaterThanOrEqual(im[i - 1].year);
    expect(im.at(-1)!.top5).toBe(3.57);
    expect(ARCHS.find((a) => a.id === "resnet")!.blocks.split("r").length - 1).toBe(50);
    expect(DEGRADATION.plain[34]).toBeGreaterThan(DEGRADATION.plain[18]);
    expect(DEGRADATION.resnet[34]).toBeLessThan(DEGRADATION.resnet[18]);
  });
  it("VGG argument: stacked 3×3 vs one big kernel", () => {
    const s = stackVsBig(2, 64);
    expect(s.rf).toBe(5);
    expect(s.stacked / s.big).toBeCloseTo(18 / 25);
    expect(stackVsBig(3, 1).stacked / stackVsBig(3, 1).big).toBeCloseTo(27 / 49);
  });
});
