export async function decodeReportPayload(encoded) {
  if (typeof DecompressionStream === "undefined")
    throw new Error(
      "Ce navigateur ne prend pas en charge la décompression du rapport.",
    );
  const binary = atob(encoded);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1)
    bytes[index] = binary.charCodeAt(index);
  const stream = new ReadableStream({
    start(controller) {
      controller.enqueue(bytes);
      controller.close();
    },
  }).pipeThrough(new DecompressionStream("gzip"));
  return JSON.parse(await new Response(stream).text());
}

export async function resolveReportVersion(catalogPayload, identity) {
  const settings = catalogPayload.analysis;
  if (identity === settings?.versions?.current_version_id)
    return catalogPayload;
  if (!settings?.offline_versions?.includes(identity))
    throw new Error("Cette version ne figure pas dans ce fichier.");
  const archive = document.getElementById(`archive-${identity}`);
  if (!archive?.textContent)
    throw new Error("Les données de la version embarquée sont absentes.");
  const payload = await decodeReportPayload(archive.textContent);
  if (payload.analysis?.versions?.current_version_id !== identity)
    throw new Error("Les données ne correspondent pas à la version choisie.");
  return payload;
}
